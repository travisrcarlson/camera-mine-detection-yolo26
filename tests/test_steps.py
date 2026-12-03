import json
from types import SimpleNamespace

import pandas as pd

from yolo26tools.runs import Run
from yolo26tools.steps import replication_metrics
from tests.test_prepare import _tables


class FakeDetector:
    """Stands in for an Ultralytics model's val(): checks that the dataset file exists when it is called."""

    def __init__(self):
        self.calls = []

    def val(self, data, split, **kw):
        assert split == "test"
        assert open(data).read().count("test: images/") == 1               # the folder was written first
        self.calls.append(data)
        box = SimpleNamespace(map50=0.8, map=0.5, mp=0.7, mr=0.6)
        return SimpleNamespace(box=box)


def test_replication_metrics_in_a_new_session(tmp_path):
    tables, roots = _tables(tmp_path)
    run = Run("yolo26s-2cls", "yolo26s.pt", "suland-rgb", 42, "replication", single_class=False)
    made = []

    def factory():
        made.append(FakeDetector())
        return made[-1]
    out = tmp_path / "out" / "replication.json"
    work = tmp_path / "empty-runtime-disk"                                 # nothing written there yet
    r = replication_metrics(factory, run, tables, roots, work, out, "cpu", {"italy_test_map50": 0.888},
                            tmp_path / "runs")
    assert [p.split("/")[-1] for p in made[0].calls] == ["data.yaml", "data_usa.yaml"]
    assert r["ours"]["italy_test"] == {"map50": 0.8, "map50_95": 0.5, "precision": 0.7, "recall": 0.6}
    assert json.loads(out.read_text())["published"] == {"italy_test_map50": 0.888}
    again = replication_metrics(factory, run, tables, roots, work, out, "cpu", {}, tmp_path / "runs")
    assert len(made) == 1 and again == r                                   # done once, then read back
