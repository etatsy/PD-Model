import ast
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"

if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from pd_model_project.config import NOTEBOOKS_DIR, RAW_DATA_PATH, ensure_directories
from pd_model_project.data_utils import (
    add_target,
    build_modeling_dataset,
    read_preview,
    write_project_summary_file,
)


def check_notebook(path: Path) -> None:
    notebook = json.loads(path.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    assert notebook["cells"], f"{path.name} has no cells"

    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            source = cell.get("source", "")
            if isinstance(source, list):
                source = "".join(source)
            ast.parse(source)


def main() -> None:
    ensure_directories()

    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(f"Raw dataset not found: {RAW_DATA_PATH}")

    preview = read_preview(nrows=200)
    required_columns = {"loan_status", "loan_amnt", "issue_d", "grade"}
    missing_columns = required_columns - set(preview.columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing expected columns: {sorted(missing_columns)}")

    target_preview = add_target(preview)
    if "target_default" not in target_preview.columns:
        raise AssertionError("Target column was not created.")

    modeling_preview = build_modeling_dataset(preview)
    if modeling_preview.empty:
        raise AssertionError("Modeling preview is empty.")

    for notebook_path in sorted(NOTEBOOKS_DIR.glob("*.ipynb")):
        check_notebook(notebook_path)

    write_project_summary_file()
    print("All project checks passed.")


if __name__ == "__main__":
    main()
