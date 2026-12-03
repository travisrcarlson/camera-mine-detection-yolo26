"""From the main repository's split files to the folders Ultralytics trains from.

Boxes in the split files are in pixels of the frame (x1, y1, x2, y2, read from Pascal VOC for AMLID and
from COCO for SULAND). YOLO labels hold one line per box: the class, then the box's centre, width and
height as fractions of the frame. Images are linked (or copied) under a flat name, so that each frame's
label sits where Ultralytics looks for it: ``images/<subset>/<name>.jpg`` with
``labels/<subset>/<name>.txt``.
"""
import json
import os
import shutil
from pathlib import Path

import pandas as pd

ONE_CLASS = {0: "mine"}


def flat_name(frame_id: str) -> str:
    """A frame's file name in a dataset folder: its path with the folders joined by double underscores."""
    return frame_id.replace("\\", "/").replace("/", "__")


def items_to_yolo_lines(items: pd.DataFrame, width: float, height: float, single_class: bool = True,
                        class_map: dict | None = None) -> list:
    """One "class cx cy w h" line per item, boxes clipped to the frame; boxes left with no area are dropped.

    With ``single_class`` every item is class 0 ("mine"); otherwise ``class_map`` gives each category's class.
    """
    if not single_class and class_map is None:
        raise ValueError("two or more classes need a class_map")
    lines = []
    for r in items.itertuples(index=False):
        x1, x2 = sorted((min(max(float(r.x1), 0.0), width), min(max(float(r.x2), 0.0), width)))
        y1, y2 = sorted((min(max(float(r.y1), 0.0), height), min(max(float(r.y2), 0.0), height)))
        if x2 - x1 <= 0 or y2 - y1 <= 0:
            continue
        cls = 0 if single_class else class_map[r.category]
        lines.append(f"{cls} {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} "
                     f"{(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}")
    return lines


def yolo_lines_to_boxes(lines, width: float, height: float) -> pd.DataFrame:
    """The pixel boxes (cls, x1, y1, x2, y2) that YOLO label lines describe, for checking labels."""
    rows = []
    for line in lines:
        c, cx, cy, w, h = line.split()
        cx, cy, w, h = float(cx) * width, float(cy) * height, float(w) * width, float(h) * height
        rows.append((int(c), cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
    return pd.DataFrame(rows, columns=["cls", "x1", "y1", "x2", "y2"])


def write_data_yaml(out_dir, subsets: dict, names: dict, filename: str = "data.yaml") -> Path:
    """Write an Ultralytics dataset file: the root, a folder per key (train, val, test) and the class names."""
    out_dir = Path(out_dir)
    lines = [f"path: {json.dumps(out_dir.absolute().as_posix())}"]
    lines += [f"{key}: {folder}" for key, folder in subsets.items()]
    lines += ["names:"] + [f"  {k}: {v}" for k, v in sorted(names.items())]
    path = out_dir / filename
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _place(src: Path, dst: Path, mode: str) -> None:
    if dst.exists() or dst.is_symlink():
        return
    if mode == "link":
        try:
            os.symlink(src.absolute(), dst)
            return
        except OSError:                       # no symbolic links here (Windows without the right, say)
            pass
    shutil.copyfile(src, dst)


def write_dataset(frames: pd.DataFrame, items: pd.DataFrame, image_root, out_dir, split_map: dict,
                  single_class: bool = True, class_map: dict | None = None, mode: str = "link") -> Path:
    """Write images and YOLO labels for the frames whose ``split`` is a key of ``split_map``, and data.yaml.

    ``split_map`` maps the main repository's split names to dataset subsets ("train", "val", "test").
    Images are found at ``image_root / frame_id`` and linked (``mode="link"``, copied where links fail)
    or copied (``mode="copy"``). A frame with no items gets an empty label file. Returns data.yaml's path.
    """
    out_dir, image_root = Path(out_dir), Path(image_root)
    if not single_class and class_map is None:
        raise ValueError("two or more classes need a class_map")
    names = ONE_CLASS if single_class else {v: k for k, v in class_map.items()}
    by_frame = {fid: g for fid, g in items.groupby("frame_id")}
    empty = items.iloc[0:0]
    for subset in sorted(set(split_map.values())):
        (out_dir / "images" / subset).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / subset).mkdir(parents=True, exist_ok=True)
    for r in frames[frames.split.isin(list(split_map))].itertuples(index=False):
        src = image_root / r.frame_id
        if not src.exists():
            raise FileNotFoundError(f"no image for frame {r.frame_id} at {src}")
        subset, name = split_map[r.split], flat_name(r.frame_id)
        _place(src, out_dir / "images" / subset / name, mode)
        lines = items_to_yolo_lines(by_frame.get(r.frame_id, empty), r.width, r.height, single_class, class_map)
        (out_dir / "labels" / subset / (Path(name).stem + ".txt")).write_text(
            "".join(line + "\n" for line in lines), encoding="utf-8")
    keys = [k for k in ("train", "val", "test") if k in set(split_map.values())]
    return write_data_yaml(out_dir, {k: f"images/{k}" for k in keys}, names)
