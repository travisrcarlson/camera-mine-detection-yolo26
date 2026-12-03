"""A copy of the main repository's reader (``minespot/yolo_io.py``: PRED_COLUMNS, OPTIONAL_COLUMNS and
``read_predictions``), so that the tests check the exported files against what the main repository
reads without importing it.
"""
import pandas as pd

PRED_COLUMNS = ["frame_id", "x1", "y1", "x2", "y2", "conf", "cls", "head", "tile", "config", "seed"]
OPTIONAL_COLUMNS = ["model", "test_set"]          # written by the comparison repository's export
_TEXT = ["frame_id", "head", "tile", "config", "model", "test_set"]


def read_predictions(path) -> pd.DataFrame:
    """The predictions CSV with PRED_COLUMNS in order (and model and test_set when present); ValueError
    when a required column is missing."""
    df = pd.read_csv(path, dtype={c: str for c in _TEXT}, keep_default_na=False)
    missing = [c for c in PRED_COLUMNS if c not in df]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    df = df[PRED_COLUMNS + [c for c in OPTIONAL_COLUMNS if c in df]].copy()
    for c in ("x1", "y1", "x2", "y2", "conf"):
        df[c] = df[c].astype(float)
    df["cls"], df["seed"] = df["cls"].astype(int), df["seed"].astype(int)
    return df
