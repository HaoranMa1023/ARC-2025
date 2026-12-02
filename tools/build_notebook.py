"""Assemble the self-contained Kaggle notebook from the modules in ``src``.

Kaggle code competitions run a single notebook without internet access, so the
notebook has to carry the source code itself: it writes every module to the working
directory with ``%%writefile`` and then starts the worker processes.

Usage:
    python tools/build_notebook.py            # write the notebook
    python tools/build_notebook.py --check    # exit with status 1 if it is out of date
"""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
NOTEBOOK = ROOT / "notebooks" / "arc-prize-2025-submission.ipynb"

# Modules in the order in which the notebook writes them.
MODULES = ["model_runner.py", "arc_loader.py", "selection.py", "async_tools.py", "common_stuff.py"]

INTRO = """\
# ARC Prize 2025: test-time training submission

Silver-medal submission (43rd of 1,455 teams) to the
[Kaggle ARC Prize 2025](https://www.kaggle.com/competitions/arc-prize-2025) competition.

The pipeline fine-tunes a language model on the test tasks themselves, decodes candidate
grids with a depth-first search over the token probabilities, and ranks the candidates by
their likelihood under augmented views of the task. The
[repository README](https://github.com/HaoranMa1023/ARC-2025) describes the approach in
more detail.

**Requirements**

- Accelerator: 4 x NVIDIA L4, internet disabled.
- Competition data: `arc-prize-2025`.
- Offline Unsloth wheelhouse at `/kaggle/input/unsloth-2024-9-post4/wheelhouse`.
- Initial checkpoint at `/kaggle/input/wb55l-nemomini-fulleval-tuned`.

This notebook is generated from the modules in `src/` by `tools/build_notebook.py`.
"""

MODULES_HEADER = """\
## 1. Source modules

The worker processes started below import these modules, so they are written to the
working directory first.
"""

MODULE_NOTES = {
    "model_runner.py": "Model loading, test-time training, DFS decoding and result decoding.",
    "arc_loader.py": "Dataset handling: loading, augmentation, text formatting and submission files.",
    "selection.py": "Algorithms that rank the candidate solutions of a task.",
    "async_tools.py": "Helpers that collect the output of the background processes.",
    "common_stuff.py": "Configuration and the training and inference entry points.",
}

SETUP_HEADER = """\
## 2. Environment setup

Unsloth is installed from the offline wheelhouse. Two small patches remove a start-up
delay and the check that rejects machines with more than one GPU; every worker process
only ever sees a single GPU.
"""

SETUP = """\
from common_stuff import *
import os
os.environ["WANDB_DISABLED"] = "true"

if not os.path.exists(os.path.join(tmp_dir, 'unsloth_installed')):  # unsloth offline install - https://stackoverflow.com/a/51646354
    !pip uninstall --yes torch accelerate
    !pip install --no-index --find-links=/kaggle/input/unsloth-2024-9-post4/wheelhouse unsloth
    # fix delay bug in get_statistics()
    !sed -i 's/^def get_statistics():/def get_statistics():\\n if False:/g' /opt/conda/lib/python3.10/site-packages/unsloth/models/_utils.py
    # fix faulty unsloth multi-gpu detection
    !sed -i "s/raise RuntimeError('Unsloth currently does not support multi GPU setups - but we are working on it!')/pass/g" /opt/conda/lib/python3.10/site-packages/unsloth/tokenizer_utils.py /opt/conda/lib/python3.10/site-packages/unsloth/models/llama.py /opt/conda/lib/python3.10/site-packages/unsloth/models/vision.py
    os.makedirs(os.path.join(tmp_dir, 'unsloth_installed'), exist_ok=True)
    print('Unsloth installed & patched.')

# remove the "training finished" markers of a previous run in the same session
for gpu in range(num_gpus):
    signal_path = f'{model_temp_storage}_gpu{gpu}_done'
    if os.path.exists(signal_path): os.rmdir(signal_path)
"""

RUN_HEADER = """\
## 3. Test-time training and inference

One training process and one inference process are started per GPU. A training process
fine-tunes the initial checkpoint on the tasks assigned to its GPU. The inference process
of the same GPU waits for the resulting adapter, fine-tunes it further on each single
task, decodes candidate solutions and scores them under augmentation.
"""

WORKER = """\
%%python --bg --proc {name}_proc{gpu}
from common_stuff import *
start_{action}(gpu={gpu})
"""

WAIT = """\
proc_exit_codes = await wait_for_subprocesses(
    {train},
    {infer},
    print_output=True
)
print(f'*** Subprocesses exit codes: {{proc_exit_codes}}')
assert all(x==0 for x in proc_exit_codes)
"""

SUBMISSION_HEADER = """\
## 4. Candidate selection and submission

The stored candidates of all processes are collected, ranked by the selection algorithm
and written to `submission.json` with two attempts per test output.
"""

SUBMISSION = """\
from common_stuff import *
with RemapCudaOOM():
    model, formatter, dataset = None, MyFormatter(), None
    decoder = Decoder(formatter, arc_test_set.split_multi_replies(), n_guesses=2, frac_score=True).from_store(infer_params['store'])
    if use_aug_score or arc_test_set.is_fake: decoder.calc_augmented_scores(model=model, store=score_temp_storage, **aug_score_params)
    submission = arc_test_set.get_submission(decoder.run_selection_algo(submission_select_algo))
    with open('submission.json', 'w') as f: json.dump(submission, f)
    if arc_test_set.is_fake:
        decoder.benchmark_selection_algos(selection_algorithms)
        with open('submission.json') as f: reload_submission = json.load(f)
        print('*** Reload score:', arc_test_set.validate_submission(reload_submission))
"""

REPORT_HEADER = """\
## 5. Validation report

This cell only runs on the public placeholder test set, whose solutions are known. It
plots every processed test output next to its ground truth and prints the accuracy.
A validation run processes a single task per GPU, so most entries of the submission
still hold the `[[0]]` placeholder and are skipped in the plots.
"""

REPORT = """\
if arc_test_set.is_fake:
    import json
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib import colors

    arc_cmap = colors.ListedColormap(['#000000', '#0074D9', '#FF4136', '#2ECC40', '#FFDC00',
                                      '#AAAAAA', '#F012BE', '#FF851B', '#7FDBFF', '#870C25'])
    arc_norm = colors.Normalize(vmin=0, vmax=9)

    def show_grid(ax, grid, title):
        ax.imshow(np.array(grid), cmap=arc_cmap, norm=arc_norm)
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])

    with open('submission.json') as f: submission = json.load(f)

    solved, total = 0, 0
    for task_id, predictions in submission.items():
        task = arc_test_set.queries[task_id]
        for test_idx, prediction in enumerate(predictions):
            truth = arc_test_set.replies[task_id][test_idx]
            attempts = [prediction['attempt_1'], prediction['attempt_2']]
            correct = [np.array_equal(attempt, truth) for attempt in attempts]
            total += 1
            solved += any(correct)
            if all(attempt == [[0]] for attempt in attempts): continue  # not processed in this run
            panels = [(task['train'][0]['input'], 'Train input'), (task['train'][0]['output'], 'Train output'),
                      (task['test'][test_idx]['input'], 'Test input'), (truth, 'Ground truth')]
            panels += [(attempt, f"Attempt {i + 1} ({'correct' if ok else 'wrong'})")
                       for i, (attempt, ok) in enumerate(zip(attempts, correct))]
            fig, axes = plt.subplots(1, len(panels), figsize=(3 * len(panels), 3.4))
            for ax, (grid, title) in zip(axes, panels): show_grid(ax, grid, title)
            fig.suptitle(f'Task {task_id}, test output {test_idx + 1}')
            plt.tight_layout()
            plt.show()
    print(f'*** Solved {solved} of {total} test outputs ({solved / total:.1%}).')
else:
    print('*** Scoring run on the hidden test set: no validation report.')
"""

METADATA = {
    "kaggle": {
        "accelerator": "nvidiaL4",
        "dataSources": [
            {"databundleVersionId": 11802066, "sourceId": 91496, "sourceType": "competition"},
            {"datasetId": 5793177, "sourceId": 9515958, "sourceType": "datasetVersion"},
            {"datasetId": 8611406, "sourceId": 13557531, "sourceType": "datasetVersion"},
        ],
        "dockerImageVersionId": 30762,
        "isGpuEnabled": True,
        "isInternetEnabled": False,
        "language": "python",
        "sourceType": "notebook",
    },
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {
        "codemirror_mode": {"name": "ipython", "version": 3},
        "file_extension": ".py",
        "mimetype": "text/x-python",
        "name": "python",
        "nbconvert_exporter": "python",
        "pygments_lexer": "ipython3",
        "version": "3.10.14",
    },
}


def read_num_gpus() -> int:
    """Return the ``num_gpus`` setting of ``src/common_stuff.py``."""
    text = (SRC / "common_stuff.py").read_text(encoding="utf-8")
    match = re.search(r"^num_gpus\s*=\s*(\d+)", text, re.MULTILINE)
    if match is None:
        raise SystemExit("num_gpus is not defined in src/common_stuff.py")
    return int(match.group(1))


def cell_sources() -> list:
    """Return the notebook cells as ``(cell_type, source)`` pairs."""
    num_gpus = read_num_gpus()
    cells = [("markdown", INTRO), ("markdown", MODULES_HEADER)]
    for name in MODULES:
        code = (SRC / name).read_text(encoding="utf-8")
        cells.append(("markdown", f"`{name}`: {MODULE_NOTES[name]}"))
        cells.append(("code", f"%%writefile {name}\n{code}"))
    cells += [("markdown", SETUP_HEADER), ("code", SETUP), ("markdown", RUN_HEADER)]
    for name, action in (("train", "training"), ("infer", "inference")):
        cells += [("code", WORKER.format(name=name, action=action, gpu=gpu)) for gpu in range(num_gpus)]
    cells.append(("code", WAIT.format(
        train=", ".join(f"train_proc{gpu}" for gpu in range(num_gpus)),
        infer=", ".join(f"infer_proc{gpu}" for gpu in range(num_gpus)),
    )))
    cells += [("markdown", SUBMISSION_HEADER), ("code", SUBMISSION), ("markdown", REPORT_HEADER), ("code", REPORT)]
    return cells


def build() -> str:
    """Return the notebook as a JSON string."""
    cells = []
    for index, (cell_type, source) in enumerate(cell_sources()):
        cell = {
            "cell_type": cell_type,
            "id": f"cell-{index:02d}",
            "metadata": {},
            "source": source.rstrip("\n").splitlines(keepends=True),
        }
        if cell_type == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    notebook = {"cells": cells, "metadata": METADATA, "nbformat": 4, "nbformat_minor": 5}
    return json.dumps(notebook, indent=1, ensure_ascii=False) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true",
                        help="only verify that the notebook matches the modules in src/")
    args = parser.parse_args()
    content = build()
    if args.check:
        current = NOTEBOOK.read_text(encoding="utf-8") if NOTEBOOK.exists() else ""
        if current != content:
            print(f"{NOTEBOOK.relative_to(ROOT)} is out of date; run tools/build_notebook.py")
            return 1
        print(f"{NOTEBOOK.relative_to(ROOT)} is up to date")
        return 0
    NOTEBOOK.parent.mkdir(parents=True, exist_ok=True)
    with open(NOTEBOOK, "w", encoding="utf-8", newline="\n") as stream:
        stream.write(content)
    print(f"wrote {NOTEBOOK.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
