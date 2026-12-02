"""Checks that the Kaggle notebook is in sync with the modules in ``src``."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import build_notebook


def load_notebook():
    return json.loads(build_notebook.NOTEBOOK.read_text(encoding="utf-8"))


def test_notebook_is_up_to_date():
    assert build_notebook.NOTEBOOK.read_text(encoding="utf-8") == build_notebook.build()


def test_notebook_embeds_every_module_verbatim():
    written = {}
    for cell in load_notebook()["cells"]:
        source = "".join(cell["source"])
        if source.startswith("%%writefile "):
            header, _, body = source.partition("\n")
            written[header.split()[1]] = body
    assert list(written) == build_notebook.MODULES
    for name, body in written.items():
        expected = (ROOT / "src" / name).read_text(encoding="utf-8").rstrip("\n")
        assert body == expected, name


def test_notebook_is_clean_and_starts_one_worker_pair_per_gpu():
    notebook = load_notebook()
    code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert all(cell["outputs"] == [] and cell["execution_count"] is None for cell in code_cells)
    workers = ["".join(cell["source"]).splitlines()[0] for cell in code_cells
               if "".join(cell["source"]).startswith("%%python --bg")]
    num_gpus = build_notebook.read_num_gpus()
    expected = [f"%%python --bg --proc {name}_proc{gpu}" for name in ("train", "infer") for gpu in range(num_gpus)]
    assert workers == expected
