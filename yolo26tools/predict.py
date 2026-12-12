"""YOLO26's boxes for one evaluation set, ready for the main repository.

``detector`` is an Ultralytics model (or anything with the same ``predict``): images are passed as lists
of at most ``batch`` paths, because Ultralytics 8.4 decodes a list source into memory whole and runs it
as one batch whatever its ``batch`` argument says; Ultralytics reports each result's path (made absolute
or not) and returns boxes in the frame's own pixels. Each frame size in a set is predicted at its own image
size (see ``sets.predict_imgsz``).
"""
from pathlib import Path

import numpy as np
import pandas as pd

from yolo26tools.export import frame_lookup, prediction_frame

HEADS = {"nms": {}, "nms-free": {"nms": False}}   # the default one-to-many head with NMS; the one-to-one head


def _array(t) -> np.ndarray:
    return t.cpu().numpy() if hasattr(t, "cpu") else np.asarray(t)


def predict_set(detector, pset, image_root, conf: float, batch: int, device, head: str = "nms", *, config: str,
                seed: int, model: str) -> pd.DataFrame:
    """A row per box for every frame of ``pset`` (rows in ``export.PRED_COLUMNS``), labelled with the
    configuration, seed and model name; RuntimeError when a frame gets no result."""
    if head not in HEADS:
        raise ValueError(f"head must be one of {sorted(HEADS)}")
    parts = [prediction_frame(np.zeros((0, 4)), [], [], "", head, "none", config, seed, model=model,
                              test_set=pset.name)]
    for (w, h), imgsz in pset.sizes.items():
        f = pset.frames[(pset.frames.width == w) & (pset.frames.height == h)]
        paths = {str(Path(image_root) / fid): fid for fid in f.frame_id}
        look, seen, files = frame_lookup(paths), set(), list(paths)
        for start in range(0, len(files), batch):
            for res in detector.predict(source=files[start:start + batch], imgsz=imgsz, conf=conf, batch=batch,
                                        device=device, stream=True, verbose=False, **HEADS[head]):
                fid = look(res.path)
                seen.add(fid)
                b = res.boxes
                parts.append(prediction_frame(_array(b.xyxy), _array(b.conf), _array(b.cls), fid, head, "none",
                                              config, seed, model=model, test_set=pset.name))
        missing = sorted(set(f.frame_id) - seen)
        if missing:
            raise RuntimeError(f"{pset.name}: no result for {len(missing)} frame(s), such as {missing[0]}")
    return pd.concat(parts, ignore_index=True)
