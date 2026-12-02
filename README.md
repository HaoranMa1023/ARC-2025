# ARC Prize 2025: Silver Medal Solution

Solution to the [Kaggle ARC Prize 2025](https://www.kaggle.com/competitions/arc-prize-2025) competition, which asks for a system that solves the abstract reasoning tasks of ARC-AGI-2 under a fixed compute budget and without internet access.

**Result:** silver medal, 43rd of 1,455 teams, with a score of 4.17 on the [private leaderboard](https://www.kaggle.com/competitions/arc-prize-2025/leaderboard).

The solution treats every task as a text-completion problem and adapts a language model to the hidden test tasks at run time.

## Approach

```
test tasks ──► text formatting ──► augmentation (transpose, rotate, recolor, reorder)
                                        │
                                        ▼
               stage 1: test-time training on all tasks of a GPU (LoRA)
                                        │
                                        ▼
               stage 2: fine-tuning on one task ──► depth-first decoding   (per task)
                                        │
                                        ▼
               scoring of every candidate under augmentation
                                        │
                                        ▼
               selection of two attempts ──► submission.json
```

1. **Text formatting.** Each grid is written as lines of digits. Demonstration pairs and the test input are concatenated into one prompt, and the model completes the output grid.
2. **Augmentation.** Tasks are transposed, rotated, recolored with a random permutation of the ten colors, and their demonstration pairs are reordered. The same augmentations are used for training, decoding, and scoring.
3. **Test-time training, stage 1.** On each GPU, a LoRA adapter (rank 32, rank-stabilized, including the embeddings) is trained for 240 steps on augmented demonstration pairs of the test tasks assigned to that GPU. Only the first 32 of the 40 decoder layers are trainable.
4. **Test-time training, stage 2.** Before a task is decoded, the adapter is reset to its stage-1 weights and fine-tuned on 128 augmented samples of that single task.
5. **Decoding.** Candidates are generated with a depth-first search over the token probabilities, which returns every completion whose total probability exceeds a threshold. The search runs on five randomly chosen augmented views of each test input.
6. **Selection.** Every distinct candidate is scored again under eight augmented views of the task. Candidates are ranked by the combined log-likelihood of the decoding and scoring passes, and the two best ones are submitted.

The work is distributed over four GPUs. Tasks are sorted by length and dealt out round-robin, and each GPU runs one training process and one inference process that waits for the adapter of its GPU.

## Repository structure

| Path | Description |
| --- | --- |
| `notebooks/arc-prize-2025-submission.ipynb` | Self-contained Kaggle notebook that runs the whole pipeline |
| `src/common_stuff.py` | Configuration and the training and inference entry points |
| `src/model_runner.py` | Model loading, test-time training, depth-first decoding, result decoding |
| `src/arc_loader.py` | Dataset handling: loading, augmentation, text formatting, submission files |
| `src/selection.py` | Candidate selection algorithms |
| `src/async_tools.py` | Helpers that collect the output of background processes |
| `tools/build_notebook.py` | Generates the notebook from the modules in `src/` |
| `tests/` | CPU-only unit tests |

Kaggle code competitions run a single notebook, so the notebook writes the modules to disk with `%%writefile` before it starts the worker processes. The notebook is generated from `src/`, which keeps the two in sync.

## Running on Kaggle

1. Create a Kaggle notebook from `notebooks/arc-prize-2025-submission.ipynb`.
2. Select the **GPU L4 x4** accelerator and turn internet access off.
3. Attach the inputs:

   | Input | Mounted at | Purpose |
   | --- | --- | --- |
   | `arc-prize-2025` competition data | `/kaggle/input/arc-prize-2025` | Tasks |
   | Unsloth wheelhouse | `/kaggle/input/unsloth-2024-9-post4/wheelhouse` | Offline installation of Unsloth 2024.9.post4 |
   | Initial checkpoint | `/kaggle/input/wb55l-nemomini-fulleval-tuned` | Model that is adapted at test time |

4. Run all cells, or submit the notebook to the competition.

The wheelhouse is a directory of wheels for Unsloth 2024.9.post4 and its dependencies, collected with `pip download` in a session with internet access. The initial checkpoint is an ARC-specific Mistral-NeMo-Minitron-8B model that is loaded in 4-bit precision. It is not part of this repository; any checkpoint that uses the same prompt format can be used instead by changing `base_model` in `src/common_stuff.py`.

The notebook has two modes, selected automatically:

- **Scoring run.** When Kaggle reruns the notebook on the hidden test set, all tasks are processed and `submission.json` is written.
- **Validation run.** In an interactive session the public placeholder test set is used, whose solutions are known. Each GPU then processes a single task with five training steps, the selection algorithms are benchmarked, and the last cell plots the predictions next to the ground truth. This checks the pipeline end to end in about six minutes.

The submission was produced in the Kaggle Python image with Python 3.10, Unsloth 2024.9.post4, and Transformers 4.44.0.

## Configuration

The main settings are defined at the top of `src/common_stuff.py`.

| Setting | Value | Meaning |
| --- | --- | --- |
| `base_model` | `/kaggle/input/wb55l-nemomini-fulleval-tuned` | Initial checkpoint |
| `num_gpus` | 4 | Number of GPUs and of training and inference process pairs |
| `train_epochs` | 4 | Color permutations per geometric view in stage 1 |
| `num_active_layers` | 32 | Decoder layers that remain trainable |
| `max_seq_length_train` | 4224 | Maximum training sequence length in tokens |
| `max_seq_length_infer` | 8192 | Maximum inference sequence length in tokens |
| `prime_on_single_task` | `True` | Enables stage-2 fine-tuning on each task |
| `max_infer_variants` | 5 | Augmented views decoded per test output |
| `infer_params["min_prob"]` | 0.5 | Probability threshold of the depth-first search |
| `use_aug_score` | `True` | Scores candidates under augmentation before selection |

After changing a module, regenerate the notebook:

```bash
python tools/build_notebook.py
```

## Development

The tests cover the parts that run without a GPU: augmentation and its inversion, grid formatting, submission files, the selection algorithms, and the consistency between `src/` and the notebook.

```bash
pip install -r requirements.txt
python -m pytest tests
```

## License

This project is licensed under the [Apache License 2.0](LICENSE). Third-party attributions are listed in [NOTICE](NOTICE).
