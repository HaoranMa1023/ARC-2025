# Copyright 2024 Daniel Franzen and Jan Disselhoff
# Modifications Copyright 2025 Haoran Ma
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# This file is derived from the ARChitects' ARC Prize 2024 solution
# (https://github.com/da-fr/arc-prize-2024). Changes for ARC Prize 2025:
#   - ARC Prize 2025 data paths and a different initial checkpoint.
#   - Four worker pairs, one per GPU (the 2024 notebook used two).
#   - Per-task fine-tuning before inference is enabled (`prime_on_single_task`).
#   - Only the first `num_active_layers` decoder layers are trained.
#   - Different LoRA, optimizer, augmentation and DFS settings.
#   - Global and per-process seeding.
#   - At most `max_infer_variants` augmented variants are decoded per test output.

"""Shared configuration and entry points of the ARC Prize 2025 submission.

Every notebook process imports this module. It defines the paths and hyperparameters
and the two entry points that run on each GPU: ``start_training`` (test-time
fine-tuning on the tasks assigned to the GPU) and ``start_inference`` (per-task
fine-tuning, DFS decoding and augmented scoring).
"""
from arc_loader import *
from model_runner import *
from selection import *
from async_tools import *
import time
import random
import numpy as np
import torch


GLOBAL_SEED = 42


def set_all_seeds(seed=GLOBAL_SEED):
    """Seed Python, NumPy and PyTorch and make cuDNN deterministic."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)


set_all_seeds()

# paths
tmp_dir = '/kaggle/temp'
arc_challenge_file = '/kaggle/input/arc-prize-2025/arc-agi_test_challenges.json'
arc_solutions_file = '/kaggle/input/arc-prize-2025/arc-agi_training_solutions.json'
model_temp_storage = os.path.join(tmp_dir, 'finetuned_model')
infer_temp_storage = os.path.join(tmp_dir, 'inference_outputs')
score_temp_storage = os.path.join(tmp_dir, 'inference_scoring')

# load datasets
arc_test_set = ArcDataset.from_file(arc_challenge_file)
if arc_test_set.is_fake: arc_test_set.load_replies(arc_solutions_file)
# arc_test_set.is_fake = False  # force full run

# models
base_model = '/kaggle/input/wb55l-nemomini-fulleval-tuned'
MyFormatter, perm_aug, max_seq_length_train, mask_first = ArcFormatter_premix_3, 'rnd_all', 4224, 1

# training & inference
num_gpus = 4  # one training and one inference process per GPU, see the notebook cells
train_epochs = 4
multi_gpu_train = True
multi_gpu_random_split = False
max_seq_length_infer = 8192
prime_on_single_task = True
num_active_layers = 32
max_infer_variants = 5
infer_params = dict(min_prob=0.5, store=infer_temp_storage, use_turbo=True)

# scoring
use_aug_score = True
aug_score_params = dict(tp=True, rot=True, perm=perm_aug, shfl_ex=True, make_unique=True, max_len=max_seq_length_infer)
submission_select_algo = score_full_probmul_3 if use_aug_score else score_all_probsum


def prepare_run(model_path, load_lora=None, train=False, gpu=None, **kwargs):
    """Load a model on one GPU and attach the LoRA adapter used for test-time training."""
    seed = GLOBAL_SEED + (0 if gpu is None else gpu)
    set_all_seeds(seed)

    if gpu is not None:
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)

    model_kwargs = dict(max_seq_length=max_seq_length_train)
    model_kwargs.update(kwargs)

    model, tokenizer, formatter = prepare_model(
        model=model_path,
        local_files_only=True,
        mode='unsloth_4bit',
        formatter=MyFormatter,
        peft=([dict(
            r=32,
            target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj', 'embed_tokens', 'lm_head'],
            lora_alpha=128,
            lora_dropout=0,
            bias="none",
            use_gradient_checkpointing=True,
            random_state=42,
            use_rslora=True,
            loftq_config=None,
        )] if train or load_lora else []) + ([load_lora] if load_lora else []),
        num_active_layers=(num_active_layers if train else None),
        **model_kwargs
    )

    if train and mask_first: formatter.collator_kwargs.update(mask_first_output=mask_first)

    return model, formatter


def prepare_dataset(formatter, train, gpu=None):
    """Build the augmented training or inference dataset of one GPU."""
    seed = GLOBAL_SEED + (0 if gpu is None else gpu)
    set_all_seeds(seed)

    ds = arc_test_set
    if multi_gpu_train and gpu is not None:
        if multi_gpu_random_split:
            # random split into equal shares; the last GPU also takes the remainder
            all_keys_shuffled = ds.shuffled(seed=123).keys
            share = len(all_keys_shuffled) // num_gpus
            start_index = gpu * share
            end_index = (gpu + 1) * share if gpu < num_gpus - 1 else len(all_keys_shuffled)
            ds = ds.change_keys(all_keys_shuffled[start_index:end_index], keep_flags=True)
        else:
            # round-robin assignment by input length, so that all GPUs get a similar workload
            ds = ds.sorted_by_len(formatter=formatter, name='input', max_of_transposed=True)
            assignment = (list(range(num_gpus)) * ds.length())[:ds.length()][::-1]
            ds = ds.change_keys((np.array(ds.keys)[np.array(assignment) == gpu]).tolist())

    if arc_test_set.is_fake: ds.keys = ds.keys[:1]  # validation runs process a single task per GPU
    if train:
        ds = ds.remove_replies()
        ds = ds.augment(tp=True, rot=True, perm=perm_aug, n=(2 if arc_test_set.is_fake else train_epochs), shfl_ex=True, shfl_keys=True)
        ds = ds.cut_to_len(formatter=formatter, name='text', max_len=max_seq_length_train, max_new_tokens=0, quiet=True)
        if arc_test_set.is_fake: ds = ds.sorted_by_len(formatter=formatter, name='text', reverse=True)
        print(f'*** -> {len(ds.keys)} training samples.')
    else:
        ds = ds.sorted_by_len(formatter=formatter, name='input', max_of_transposed=True)
        ds = ds.split_multi_replies()
        ds = ds.augment(tp=True, rot=True, n=2, seed=42, perm=perm_aug, shfl_ex=True).interleave(ds.length())
        ds = ds.cut_to_len(formatter=formatter, name='input', max_len=max_seq_length_infer, quiet=True)
        print(f'*** -> {len(ds.keys)} augmented inference samples.')
        # decode only a random subset of the augmented variants of every test output
        grouped_keys = {}
        for key in ds.keys:
            grouped_keys.setdefault(key.split('.')[0], []).append(key)
        final_keys = []
        for base_key in sorted(grouped_keys):
            final_keys.extend(np.random.permutation(grouped_keys[base_key]).tolist()[:max_infer_variants])
        ds = ds.change_keys(final_keys)
    return ds


def start_training(gpu):
    """Fine-tune the initial checkpoint on the test tasks assigned to one GPU."""
    seed = GLOBAL_SEED + gpu
    set_all_seeds(seed)

    try:
        storage_path = f'{model_temp_storage}_gpu{gpu}'
        if gpu == 0 or multi_gpu_train:
            with RemapCudaOOM():
                model, formatter = prepare_run(base_model, train=True, gpu=gpu)
                dataset = prepare_dataset(formatter, train=True, gpu=gpu if multi_gpu_train else None)
                model, trainer_stats = training_run(
                    model, formatter, dataset, store=storage_path,
                    max_seq_length=max_seq_length_train,
                    grad_acc_fix=False,
                    train_args=dict(
                        per_device_train_batch_size=8,
                        gradient_accumulation_steps=1,
                        warmup_steps=48,
                        num_train_epochs=1,
                        max_steps=5 if arc_test_set.is_fake else 240,
                        learning_rate=1e-4,
                        embedding_learning_rate=1e-5,
                        logging_steps=10,
                        optim="adamw_8bit",
                        weight_decay=0.01,
                        lr_scheduler_type='cosine',  # "linear", "cosine",
                        seed=42,
                        output_dir=os.path.join(tmp_dir, 'checkpoints'),
                        save_strategy="no",
                        report_to='none',
                    ),
                )
                mem_info()
    finally:
        # tell the inference process of this GPU that the adapter is ready (or that training failed)
        os.makedirs(f'{storage_path}_done', exist_ok=True)


def start_inference(gpu):
    """Wait for the adapter of one GPU, then decode and score its test tasks."""
    seed = GLOBAL_SEED + gpu + 100
    set_all_seeds(seed)

    storage_path = f'{model_temp_storage}_gpu{gpu if multi_gpu_train else 0}'
    while not os.path.exists(f'{storage_path}_done'): time.sleep(15)
    with RemapCudaOOM():
        model, formatter = prepare_run(storage_path, gpu=gpu)
        dataset = prepare_dataset(formatter, train=False, gpu=gpu)
        retrainer = None if not prime_on_single_task else Retrainer(
            n=128,
            aug_opts=dict(tp=True, rot=True, perm=perm_aug, shfl_ex=True),
            reload_state_dict=get_and_fix_peft_weights(storage_path),
            formatter=formatter,
            max_seq_length=max_seq_length_infer,
            grad_acc_fix=False,
            train_args=dict(
                per_device_train_batch_size=8,
                gradient_accumulation_steps=1,
                warmup_steps=4,
                num_train_epochs=1,
                learning_rate=5e-5,
                embedding_learning_rate=0,
                logging_steps=8,
                optim="adamw_8bit",
                weight_decay=0.01,
                lr_scheduler_type='constant',  # "linear", "cosine",
                seed=42,
                output_dir='tmp_output',
                save_strategy='no',
                report_to='none',
            ),
        )
        decoder = Decoder(formatter, arc_test_set.split_multi_replies(), n_guesses=2, prob_baseline=0.05)
        inference_run_v2(model, formatter, dataset, decoder, retrain=retrainer, **infer_params)
        if use_aug_score or arc_test_set.is_fake: decoder.calc_augmented_scores(model=model, store=score_temp_storage, **aug_score_params)
        mem_info()


class RemapCudaOOM:
    """Replace the submission with an invalid file when a process runs out of GPU memory.

    A scoring error is easier to notice than a submission that silently misses tasks.
    """

    def __enter__(self): pass

    def __exit__(self, exc_type, exc_value, traceback):
        oom_errors = ["CUDA out of memory", "Make sure you have enough GPU RAM", "does not fit any GPU's remaining memory"]
        if exc_value and any(x in str(exc_value) for x in oom_errors):
            with open('submission.json', 'w') as f: f.write('cause submission scoring error')
