"""The configurations YOLO26 trains as, and the sets it predicts on, as the main repository defines them.

The names, splits, blends and filters follow ``minespot/experiments.py`` (its CONFIGS) and the frame
selection follows ``frames_for_training`` and ``frames_for_test`` in ``minespot/pipeline.py``, so that
the main repository's notebook 05 scores YOLO26's predictions on exactly the frames it scores its own
CNN on: the headline (AMLID's RGB, 20% and thermal blends; SULAND Italy) and AMLID's shift pairs.
A blend of None means the survey blend, which the main repository's notebook 02 chooses.

Image size at prediction time: a model trained at ``imgsz`` on frames whose longer side is L sees the
camera's pixels at imgsz / L network pixels each. A test "as filmed" keeps that scale; a "rescaled"
test multiplies it by median_train / median_test (the items' median longer sides in tile_specs.json),
so that the items' median size matches training. Ultralytics maps the boxes back to the frame's pixels.
"""
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TestSet:
    __test__ = False                     # not a pytest test class
    name: str
    dataset: str
    split: str
    filters: dict = field(default_factory=dict)
    blend: object = 0                    # AMLID: 0-100; None = the survey blend; SULAND: None
    rescale: bool = False


@dataclass(frozen=True)
class Config:
    name: str
    dataset: str
    blend: object
    train_filters: dict
    tests: tuple


def _amlid(blend, name="amlid-test", filters=None, rescale=False):
    return TestSet(name + ("-rescaled" if rescale else ""), "amlid", "test", filters or {}, blend, rescale)


def _suland(split, rescale=False):
    base = {"test": "suland-ita", "usa": "suland-usa"}[split]
    return TestSet(base + ("-rescaled" if rescale else ""), "suland", split, {}, None, rescale)


_DRONE_TO_GROUND = (_suland("test"), _suland("test", True), _suland("usa"), _suland("usa", True))
_SHIFTS = {
    "amlid-low": ({"band": "5-10 m"}, _amlid(None, "amlid-test-15-20m", {"altitude": [15, 20]})),
    "amlid-high": ({"band": "15-20 m"}, _amlid(None, "amlid-test-15-20m", {"altitude": [15, 20]})),
    "amlid-may": ({"season": "May"}, _amlid(None, "amlid-test-january", {"season": "January"})),
    "amlid-january": ({"season": "January"}, _amlid(None, "amlid-test-january", {"season": "January"})),
    "amlid-noon": ({"time": "noon"}, _amlid(None, "amlid-test-pre-sunset", {"time": "pre-sunset"})),
    "amlid-presunset": ({"time": "pre-sunset"}, _amlid(None, "amlid-test-pre-sunset", {"time": "pre-sunset"})),
}
HEADLINE = ("amlid-rgb", "amlid-b20", "amlid-thermal", "suland-rgb")
CONFIGS = {c.name: c for c in [
    Config("amlid-rgb", "amlid", 0, {}, (_amlid(0),) + _DRONE_TO_GROUND),
    Config("amlid-b20", "amlid", 20, {}, (_amlid(20),)),
    Config("amlid-thermal", "amlid", 100, {}, (_amlid(100),)),
    Config("suland-rgb", "suland", None, {}, (_suland("test"), _suland("usa"), _amlid(0), _amlid(0, rescale=True))),
    *[Config(n, "amlid", None, f, (t,)) for n, (f, t) in _SHIFTS.items()],
]}


def fill_blend(config: Config, blend) -> Config:
    """The configuration with the survey blend in place of every None blend on AMLID."""
    tests = tuple(replace(t, blend=blend) if t.dataset == "amlid" and t.blend is None else t for t in config.tests)
    return replace(config, blend=blend if (config.dataset == "amlid" and config.blend is None) else config.blend,
                   tests=tests)


def select(frames: pd.DataFrame, filters: dict) -> pd.DataFrame:
    """The rows matching every filter: a value matches by equality, a list by membership."""
    mask = pd.Series(True, index=frames.index)
    for col, val in filters.items():
        if col not in frames:
            raise KeyError(f"no column {col!r} to filter on")
        mask &= frames[col].isin(list(val)) if isinstance(val, (list, tuple, set)) else frames[col] == val
    return frames[mask]


def _pick(dataset, split, blend, filters, amlid, suland):
    if dataset == "amlid":
        if blend is None:
            raise ValueError("an AMLID set with no blend: fill in the survey blend first (fill_blend)")
        frames, items = amlid
        f = select(frames[(frames.split == split) & (frames.blend == blend)], filters)
    else:
        frames, items = suland
        f = select(frames[frames.split == split], filters)
    return f, items[items.frame_id.isin(f.frame_id)]


def train_frames(config: Config, split: str, amlid, suland):
    """(frames, items) of a configuration's training condition in ``split`` ("train" or "val")."""
    return _pick(config.dataset, split, config.blend, config.train_filters, amlid, suland)


def test_frames(test: TestSet, amlid, suland):
    """(frames, items) of a test set."""
    return _pick(test.dataset, test.split, test.blend, test.filters, amlid, suland)


test_frames.__test__ = False             # not a pytest test function


def predict_imgsz(train_imgsz: int, train_long_side: float, test_long_side: float, median_train: float | None = None,
                  median_test: float | None = None, rescale: bool = False, stride: int = 32) -> int:
    """The image size to predict at (a multiple of ``stride``): the training's network pixels per camera
    pixel as filmed, or that scale times median_train / median_test when ``rescale``."""
    scale = train_imgsz / train_long_side
    if rescale:
        if not median_train or not median_test:
            raise ValueError("a rescaled set needs both median item sizes")
        scale *= median_train / median_test
    return max(stride, int(round(scale * test_long_side / stride)) * stride)


@dataclass
class PredictSet:
    """One set to predict on: its frames and items, and the image size for each frame size in it."""
    name: str
    dataset: str
    frames: pd.DataFrame
    items: pd.DataFrame
    sizes: dict                          # (width, height) -> imgsz

    @property
    def imgsz(self) -> int:
        values = set(self.sizes.values())
        if len(values) != 1:
            raise ValueError(f"{self.name}: frames of several sizes, image sizes {sorted(values)}")
        return values.pop()


def _long_side(frames: pd.DataFrame) -> float:
    return float(np.median(np.maximum(frames.width, frames.height)))


def eval_sets(config: Config, train_imgsz: int, amlid, suland, specs: dict, same_dataset_only: bool = False) -> list:
    """The validation frames ("val") and each test set of ``config``, with the image size to predict at."""
    tf, _ = train_frames(config, "train", amlid, suland)
    if tf.empty:
        raise ValueError(f"{config.name}: no training frames, so no image scale to predict at")
    train_long = _long_side(tf)
    out = []
    pairs = [("val", config.dataset, *train_frames(config, "val", amlid, suland), False)]
    for t in config.tests:
        if same_dataset_only and t.dataset != config.dataset:
            continue
        pairs.append((t.name, t.dataset, *test_frames(t, amlid, suland), t.rescale))
    for name, dataset, f, it, rescale in pairs:
        sizes = {}
        for (w, h), _ in f.groupby(["width", "height"]):
            sizes[(int(w), int(h))] = predict_imgsz(train_imgsz, train_long, max(w, h),
                                                    specs[config.dataset]["median_px"], specs[dataset]["median_px"],
                                                    rescale=rescale)
        out.append(PredictSet(name, dataset, f, it, sizes))
    return out
