import json
from pathlib import Path


def test_kaggle_training_notebook_is_valid_and_full_run_defaults_off():
    notebook_path = Path(__file__).resolve().parents[1] / "kaggle" / "SHIFT-1-Flash_Training.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    code = []
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            source = "".join(cell["source"])
            compile(source, f"{notebook_path}::{cell.get('id', 'cell')}", "exec")
            code.append(source)
    all_code = "\n".join(code)
    assert "RUN_FULL_TRAINING = False" in all_code
    assert "scripts/gpu_readiness.py" in all_code
    assert "scripts/smoke_training.py" in all_code
    assert "scripts/benchmark.py" in all_code
