"""YOLO26's boxes as rows for the main repository.

The main repository reads one file per run with ``minespot.yolo_io.read_predictions``: a row per box at
a confidence floor of 0.001, in the frame's own pixels, with the head ("nms" for the default one-to-many
head with NMS, "nms-free" for ``nms=False``), the tile setting ("none": whole frames), the configuration
and seed it was trained as, the model and the evaluation set. Files are gzipped CSV.
"""
from pathlib import Path

import numpy as np
import pandas as pd

PRED_COLUMNS = ["frame_id", "x1", "y1", "x2", "y2", "conf", "cls", "head", "tile", "config", "seed", "model",
                "test_set"]


def prediction_rows(boxes_xyxy, conf, cls, frame_id: str, head: str, tile: str, config: str, seed: int, *,
                    model: str, test_set: str) -> list:
    """One dict per box (keys in PRED_COLUMNS order); ``boxes_xyxy`` is (N, 4) in the frame's pixels."""
    b = np.asarray(boxes_xyxy, dtype=float)
    if b.size == 0:
        b = b.reshape(0, 4)
    if b.ndim != 2 or b.shape[1] != 4:
        raise ValueError(f"boxes must be (N, 4), got {b.shape}")
    c, k = np.asarray(conf, dtype=float).ravel(), np.asarray(cls).ravel()
    if not len(b) == len(c) == len(k):
        raise ValueError(f"{len(b)} boxes, {len(c)} confidences and {len(k)} classes")
    return [dict(zip(PRED_COLUMNS, (frame_id, *map(float, box), float(p), int(q), head, tile, config, int(seed),
                                    model, test_set)))
            for box, p, q in zip(b, c, k)]


def prediction_frame(boxes_xyxy, conf, cls, frame_id, head: str, tile: str, config: str, seed: int, *,
                     model: str, test_set: str) -> pd.DataFrame:
    """The same rows as ``prediction_rows`` as one DataFrame (for many boxes at once); ``frame_id`` is one
    id or one per box."""
    b = np.asarray(boxes_xyxy, dtype=float)
    if b.size == 0:
        b = b.reshape(0, 4)
    if b.ndim != 2 or b.shape[1] != 4:
        raise ValueError(f"boxes must be (N, 4), got {b.shape}")
    c, k = np.asarray(conf, dtype=float).ravel(), np.asarray(cls).ravel().astype(int)
    if not len(b) == len(c) == len(k):
        raise ValueError(f"{len(b)} boxes, {len(c)} confidences and {len(k)} classes")
    n = len(b)
    fids = np.full(n, frame_id, dtype=object) if isinstance(frame_id, str) else np.asarray(frame_id, dtype=object)
    if len(fids) != n:
        raise ValueError(f"{len(fids)} frame ids for {n} boxes")
    return pd.DataFrame({"frame_id": fids, "x1": b[:, 0], "y1": b[:, 1], "x2": b[:, 2], "y2": b[:, 3], "conf": c,
                         "cls": k, "head": head, "tile": tile, "config": config, "seed": int(seed), "model": model,
                         "test_set": test_set}, columns=PRED_COLUMNS)


def write_predictions(rows, path) -> Path:
    """Write the rows (a list of dicts or a DataFrame) as CSV, gzipped when the name ends in .gz, with
    coordinates to 0.01 pixel; the file is written whole or not at all."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = rows.copy() if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows, columns=PRED_COLUMNS)
    df = df[PRED_COLUMNS]
    for col in ("x1", "y1", "x2", "y2"):
        df[col] = df[col].astype(float).round(2)
    df["conf"] = df["conf"].astype(float).round(6)
    tmp = path.with_name(path.name + ".part")
    df.to_csv(tmp, index=False, compression="gzip" if path.suffix == ".gz" else None)
    tmp.replace(path)
    return path


def frame_lookup(path_to_frame: dict):
    """A function from an image path, as given or made absolute (as Ultralytics reports it), to its frame id."""
    table = {}
    for p, fid in path_to_frame.items():
        table[str(p)] = fid
        table[str(Path(p).absolute())] = fid

    def look(path) -> str:
        key = str(path)
        if key in table:
            return table[key]
        key = str(Path(path).absolute())
        if key in table:
            return table[key]
        raise KeyError(f"no frame for image {path}")
    return look
