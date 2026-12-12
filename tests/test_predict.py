from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from yolo26tools.export import PRED_COLUMNS
from yolo26tools.predict import predict_set
from yolo26tools.sets import PredictSet


class FakeModel:
    """Stands in for an Ultralytics model: two boxes per image, results in sorted path order (any order
    must do), and a record of each call's arguments and of the paths each call was given."""

    def __init__(self, skip=()):
        self.calls, self.sources, self.skip = [], [], set(skip)

    def predict(self, source, **kw):
        self.calls.append(kw)
        self.sources.append(list(source))
        for p in sorted(source):
            if Path(p).name in self.skip:
                continue
            boxes = SimpleNamespace(xyxy=np.array([[1.0, 2.0, 3.0, 4.0], [5, 6, 7, 8]]), conf=np.array([0.5, 0.002]),
                                    cls=np.array([0.0, 0.0]))
            yield SimpleNamespace(path=str(Path(p).absolute()), boxes=boxes)


def _set(tmp_path):
    frames = pd.DataFrame({"frame_id": ["b/2.jpg", "a/1.jpg", "c/3.jpg"], "width": [640, 640, 1440],
                           "height": [512, 512, 1920]})
    return PredictSet("amlid-test", "amlid", frames, frames.iloc[0:0], {(640, 512): 640, (1440, 1920): 1920})


def test_predict_set_rows_per_box_with_image_size_per_frame_size(tmp_path):
    model = FakeModel()
    df = predict_set(model, _set(tmp_path), tmp_path, conf=0.001, batch=8, device="cpu", head="nms",
                     config="amlid-rgb", seed=1, model="yolo26s")
    assert df.columns.tolist() == PRED_COLUMNS and len(df) == 6
    assert sorted(df.frame_id.unique()) == ["a/1.jpg", "b/2.jpg", "c/3.jpg"]
    assert set(df.test_set) == {"amlid-test"} and set(df.seed) == {1} and set(df["head"]) == {"nms"}
    assert [c["imgsz"] for c in model.calls] == [640, 1920]
    assert all(c["conf"] == 0.001 and c["stream"] and c["batch"] == 8 and "nms" not in c for c in model.calls)


def test_predict_set_nms_free_head_and_missing_frames(tmp_path):
    model = FakeModel()
    df = predict_set(model, _set(tmp_path), tmp_path, conf=0.001, batch=8, device="cpu", head="nms-free",
                     config="amlid-rgb", seed=0, model="yolo26s")
    assert all(c["nms"] is False for c in model.calls) and set(df["head"]) == {"nms-free"}
    with pytest.raises(RuntimeError, match="1 frame"):
        predict_set(FakeModel(skip={"2.jpg"}), _set(tmp_path), tmp_path, conf=0.001, batch=8, device="cpu",
                    head="nms", config="amlid-rgb", seed=0, model="yolo26s")
    with pytest.raises(ValueError):
        predict_set(model, _set(tmp_path), tmp_path, conf=0.001, batch=8, device="cpu", head="one-to-one",
                    config="amlid-rgb", seed=0, model="yolo26s")


def test_predict_set_gives_each_call_at_most_batch_images(tmp_path):
    """Ultralytics 8.4 decodes a list source into memory whole and runs it as one batch, whatever ``batch``
    says: 2,836 SULAND frames of 1440x1920 took the L4 runtime past its 53 GB of RAM on 2026-12-12."""
    ids = [f"v/{i}.jpg" for i in range(5)]
    frames = pd.DataFrame({"frame_id": ids, "width": 1440, "height": 1920})
    pset = PredictSet("suland-ita", "suland", frames, frames.iloc[0:0], {(1440, 1920): 640})
    model = FakeModel()
    df = predict_set(model, pset, tmp_path, conf=0.001, batch=2, device="cpu", head="nms",
                     config="suland-rgb", seed=0, model="yolo26s")
    assert [len(s) for s in model.sources] == [2, 2, 1]
    assert sorted(p for s in model.sources for p in s) == sorted(str(tmp_path / i) for i in ids)
    assert sorted(df.frame_id.unique()) == sorted(ids) and len(df) == 10
