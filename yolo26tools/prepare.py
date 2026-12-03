"""The dataset folder each run trains from, and a check of its labels.

One folder per configuration and class setting, under ``WORK/datasets/``: the configuration's training
frames as ``train`` and its validation frames as ``val`` (the main repository's split), linked from the
image roots. The two-class replication on SULAND also gets Italy's test split as ``test`` and the US
sequences in ``images/usa``, with ``data_usa.yaml`` pointing its test set there, so that Ultralytics'
own mAP can be set beside the published row.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

from yolo26tools.convert import flat_name, write_data_yaml, write_dataset, yolo_lines_to_boxes
from yolo26tools.sets import CONFIGS, fill_blend, test_frames, train_frames

SULAND_CLASSES = {"PFM-1": 0, "PMA-2": 1}       # SULAND v2's COCO category ids 0 and 1


def dataset_dir(work, run) -> Path:
    return Path(work) / "datasets" / f"{run.config}-{'1cls' if run.single_class else '2cls'}"


def run_config(run, survey_blend):
    """The run's configuration, with the survey blend filled in where the main repository leaves it open."""
    return fill_blend(CONFIGS[run.config], survey_blend)


def dataset_frames(run, tables: dict):
    """(frames, items, split_map, class_map) for the run's dataset folder; ``tables`` is what
    ``read_main_outputs`` returns."""
    config = run_config(run, tables["survey_blend"])
    amlid, suland = tables["amlid"], tables["suland"]
    parts = [train_frames(config, "train", amlid, suland), train_frames(config, "val", amlid, suland)]
    split_map, class_map = {"train": "train", "val": "val"}, None
    if not run.single_class:
        if config.dataset != "suland":
            raise ValueError("two classes only for the SULAND replication")
        class_map = SULAND_CLASSES
        for t in config.tests:
            if t.dataset == "suland" and not t.rescale:
                parts.append(test_frames(t, amlid, suland))
                split_map[t.split] = t.split                       # "test" (Italy) and "usa"
    frames = pd.concat([f for f, _ in parts], ignore_index=True)
    items = pd.concat([i for _, i in parts], ignore_index=True)
    return frames, items, split_map, class_map


def build_dataset(run, tables: dict, roots: dict, work) -> Path:
    """Write (or refresh) the run's dataset folder; returns its data.yaml. ``roots`` maps "amlid" and
    "suland" to their image roots."""
    frames, items, split_map, class_map = dataset_frames(run, tables)
    dataset = CONFIGS[run.config].dataset
    out = dataset_dir(work, run)
    yaml = write_dataset(frames, items, roots[dataset], out, split_map, run.single_class, class_map)
    if "usa" in split_map:
        names = {v: k for k, v in SULAND_CLASSES.items()}
        write_data_yaml(out, {"train": "images/train", "val": "images/val", "test": "images/usa"}, names,
                        "data_usa.yaml")
    return yaml

def check_labels(folder, frames: pd.DataFrame, items: pd.DataFrame, split_map: dict) -> dict:
    """Read every label file back into pixel boxes and compare them with the frame's items clipped to the
    frame; AssertionError when a file is missing or holds a different number of boxes."""
    folder = Path(folder)
    by_frame = {fid: g for fid, g in items.groupby("frame_id")}
    worst, labels, n_items, n_frames = 0.0, 0, 0, 0
    present = {sub: set(os.listdir(folder / "labels" / sub)) for sub in set(split_map.values())}
    for r in frames[frames.split.isin(list(split_map))].itertuples(index=False):
        sub, stem = split_map[r.split], Path(flat_name(r.frame_id)).stem
        assert f"{stem}.txt" in present[sub], f"no label file for {r.frame_id}"
        got = yolo_lines_to_boxes((folder / "labels" / sub / f"{stem}.txt").read_text().splitlines(), r.width, r.height)
        it = by_frame.get(r.frame_id, items.iloc[0:0])
        box = it[["x1", "y1", "x2", "y2"]].to_numpy(float).clip(0, [r.width, r.height, r.width, r.height])
        box = box[(box[:, 2] > box[:, 0]) & (box[:, 3] > box[:, 1])]
        assert len(got) == len(box), f"{r.frame_id}: {len(got)} labels for {len(box)} boxes"
        if len(box):
            worst = max(worst, float(np.abs(got[["x1", "y1", "x2", "y2"]].to_numpy() - box).max()))
        labels, n_items, n_frames = labels + len(got), n_items + len(it), n_frames + 1
    return {"frames": n_frames, "labels": labels, "items": n_items, "dropped_outside_frame": n_items - labels,
            "max_error_px": round(worst, 4)}


def trainable(run, tables: dict) -> bool:
    """Whether the run has items in both its training and its validation frames (the main repository skips
    a CNN run without positives in either, so both systems run on the same configurations)."""
    config = run_config(run, tables["survey_blend"])
    amlid, suland = tables["amlid"], tables["suland"]
    return all(len(train_frames(config, s, amlid, suland)[1]) > 0 for s in ("train", "val"))
