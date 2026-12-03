import json

import pandas as pd
import pytest

from yolo26tools.runs import CUT_ORDER, plan_runs, train_state
from yolo26tools.sets import CONFIGS, eval_sets, fill_blend, predict_imgsz, test_frames, train_frames


def test_set_names_match_the_main_repository():
    # The test sets of minespot/experiments.py's CONFIGS for the configurations YOLO26 trains on
    # (compared with it on 2026-12-03); notebook 05 there matches predictions to sets by these names.
    expected = {
        "amlid-rgb": ["amlid-test", "suland-ita", "suland-ita-rescaled", "suland-usa", "suland-usa-rescaled"],
        "amlid-b20": ["amlid-test"], "amlid-thermal": ["amlid-test"],
        "suland-rgb": ["suland-ita", "suland-usa", "amlid-test", "amlid-test-rescaled"],
        "amlid-low": ["amlid-test-15-20m"], "amlid-high": ["amlid-test-15-20m"],
        "amlid-may": ["amlid-test-january"], "amlid-january": ["amlid-test-january"],
        "amlid-noon": ["amlid-test-pre-sunset"], "amlid-presunset": ["amlid-test-pre-sunset"]}
    assert {n: [t.name for t in c.tests] for n, c in CONFIGS.items()} == expected
    assert CONFIGS["amlid-b20"].blend == 20 and CONFIGS["amlid-thermal"].tests[0].blend == 100
    assert CONFIGS["amlid-low"].train_filters == {"band": "5-10 m"}
    assert CONFIGS["amlid-may"].tests[0].filters == {"season": "January"}


def _tables():
    amlid = pd.DataFrame({
        "frame_id": [f"f{i}" for i in range(8)],
        "split": ["train", "train", "val", "test", "test", "train", "test", "val"],
        "blend": [0, 20, 0, 0, 0, 0, 20, 20],
        "band": ["5-10 m", "5-10 m", "5-10 m", "15-20 m", "5-10 m", "15-20 m", "15-20 m", "15-20 m"],
        "altitude": [None, None, None, 15, 5, None, 20, None],
        "season": ["May"] * 4 + ["January"] * 4, "time": ["noon"] * 8, "width": [640] * 8, "height": [512] * 8})
    a_items = pd.DataFrame({"frame_id": ["f0", "f3", "f5", "f6"], "x1": [1, 1, 1, 1], "y1": [1, 1, 1, 1],
                            "x2": [9, 9, 9, 9], "y2": [9, 9, 9, 9], "category": ["AP-metal"] * 4})
    suland = pd.DataFrame({"frame_id": ["s0", "s1", "s2", "s3"], "split": ["train", "val", "test", "usa"],
                           "video": ["v", "v", "w", "u"], "width": [1440] * 4, "height": [1920] * 4})
    s_items = pd.DataFrame({"frame_id": ["s0"], "x1": [1], "y1": [1], "x2": [9], "y2": [9], "category": ["PFM-1"]})
    return (amlid, a_items), (suland, s_items)


def test_selection_by_split_blend_and_filters():
    amlid, suland = _tables()
    f, it = train_frames(CONFIGS["amlid-rgb"], "train", amlid, suland)
    assert f.frame_id.tolist() == ["f0", "f5"] and it.frame_id.tolist() == ["f0", "f5"]
    f, _ = train_frames(CONFIGS["amlid-b20"], "val", amlid, suland)
    assert f.frame_id.tolist() == ["f7"]
    low = fill_blend(CONFIGS["amlid-low"], 0)
    assert low.blend == 0 and low.tests[0].blend == 0
    assert train_frames(low, "train", amlid, suland)[0].frame_id.tolist() == ["f0"]
    assert test_frames(low.tests[0], amlid, suland)[0].frame_id.tolist() == ["f3"]       # altitude 15 or 20 at blend 0
    assert test_frames(CONFIGS["suland-rgb"].tests[1], amlid, suland)[0].frame_id.tolist() == ["s3"]
    assert train_frames(CONFIGS["suland-rgb"], "train", amlid, suland)[1].frame_id.tolist() == ["s0"]
    with pytest.raises(ValueError):
        train_frames(CONFIGS["amlid-may"], "train", amlid, suland)                            # survey blend not filled


def test_eval_sets_carry_size_and_imgsz():
    amlid, suland = _tables()
    specs = {"amlid": {"median_px": 35.0}, "suland": {"median_px": 160.85}}
    sets = {s.name: s for s in eval_sets(CONFIGS["amlid-rgb"], 640, amlid, suland, specs)}
    assert list(sets) == ["val", "amlid-test", "suland-ita", "suland-ita-rescaled", "suland-usa", "suland-usa-rescaled"]
    assert sets["val"].imgsz == 640 and sets["amlid-test"].frames.frame_id.tolist() == ["f3", "f4"]
    assert sets["suland-ita"].imgsz == 1920 and sets["suland-ita-rescaled"].imgsz == 416
    assert sets["suland-ita"].dataset == "suland"
    only = eval_sets(CONFIGS["amlid-rgb"], 640, amlid, suland, specs, same_dataset_only=True)
    assert [s.name for s in only] == ["val", "amlid-test"]
    s = {x.name: x for x in eval_sets(CONFIGS["suland-rgb"], 640, amlid, suland, specs)}
    assert s["val"].imgsz == 640 and s["amlid-test"].imgsz == 224 and s["amlid-test-rescaled"].imgsz == 992


def test_predict_imgsz_keeps_pixel_scale_or_matches_item_size():
    # Trained at 640 on 640-wide AMLID frames (one network pixel per camera pixel): SULAND's
    # 1920-pixel frames as filmed keep that scale; rescaled, the items' median size matches training.
    assert predict_imgsz(640, 640, 1920) == 1920
    assert predict_imgsz(640, 640, 1920, 35.0, 160.85, rescale=True) == 416               # 417.8 to a multiple of 32
    # Trained at 640 on SULAND's 1920-pixel frames (a third): AMLID frames as filmed at a third.
    assert predict_imgsz(640, 1920, 640) == 224                                          # 213.3
    assert predict_imgsz(640, 1920, 640, 160.85, 35.0, rescale=True) == 992             # 980.4
    assert predict_imgsz(640, 640, 640) == 640 and predict_imgsz(1280, 640, 640) == 1280
    assert predict_imgsz(640, 1920, 10) == 32                                             # never below one stride
    with pytest.raises(ValueError):
        predict_imgsz(640, 640, 1920, rescale=True)                                       # rescale needs both medians


def test_runs_order_parts_and_cuts():
    runs = plan_runs(survey_blend=20)
    head = [r for r in runs if r.part == "headline"]
    assert len(head) == 12 and {r.config for r in head} == {"amlid-rgb", "amlid-b20", "amlid-thermal", "suland-rgb"}
    assert all(r.model == "yolo26s" and r.imgsz == 640 and r.single_class and r.seed in (0, 1, 2) for r in head)
    rep = [r for r in runs if r.part == "replication"]
    assert len(rep) == 1 and rep[0].config == "suland-rgb" and rep[0].model == "yolo26s-2cls"
    assert (rep[0].imgsz, rep[0].epochs, rep[0].batch, rep[0].seed, rep[0].single_class) == (640, 100, 16, 42, False)
    assert {r.model for r in runs if r.part == "ablations"} == {"yolo26s-p2", "yolo26s-1280"}
    assert [r.weights for r in runs if r.model == "yolo26s-p2"] == ["yolo26s-p2.yaml"]
    assert all(r.pretrained == "yolo26s.pt" for r in runs if r.model == "yolo26s-p2")
    assert {r.config for r in runs if r.part == "shifts"} == {"amlid-low", "amlid-high", "amlid-may", "amlid-january",
                                                              "amlid-noon", "amlid-presunset"}
    assert len({r.name for r in runs}) == len(runs)                                       # unique run names
    order = [r.part for r in runs]                     # the replication first; what is cut first runs last
    assert CUT_ORDER == ("ablations", "yolo26m", "shifts")
    assert order[0] == "replication" and order.index("headline") < order.index("shifts") < order.index("yolo26m") \
        < order.index("ablations") and order[-1] == "ablations"
    assert [r.config for r in head[:4]] == ["amlid-rgb", "amlid-b20", "amlid-thermal", "suland-rgb"]  # seed 0 first
    assert [r.variants for r in head if r.config == "suland-rgb"] == [("nms-free",)] * 3
    assert all(r.variants == () for r in runs if r.config != "suland-rgb" or r.part != "headline")
    assert [r.part for r in plan_runs(20, cuts=1)].count("ablations") == 0
    kept = {r.part for r in plan_runs(20, cuts=3)}
    assert kept == {"headline", "replication"}
    assert "shifts" not in {r.part for r in plan_runs(None)}                              # no survey blend yet
    assert all(r.config.startswith("amlid") for r in runs if r.part == "yolo26m")
    with pytest.raises(ValueError):
        plan_runs(20, cuts=4)


def test_train_state(tmp_path):
    d = tmp_path / "run"
    assert train_state(d, 3) == "new"
    (d / "weights").mkdir(parents=True)
    (d / "weights" / "last.pt").write_bytes(b"x")
    assert train_state(d, 3) == "partial"
    (d / "results.csv").write_text("epoch,loss\n1,0.5\n2,0.4\n3,0.3\n")
    assert train_state(d, 3) == "partial"                                                 # no best weights yet
    (d / "weights" / "best.pt").write_bytes(b"x")
    assert train_state(d, 3) == "done"
    (d / "results.csv").write_text("epoch,loss\n1,0.5\n")
    assert train_state(d, 3) == "partial"
    (d / "done.json").write_text(json.dumps({"seconds": 1}))
    assert train_state(d, 3) == "done"


def test_time_estimate_groups_runs_that_cost_the_same():
    from yolo26tools.runs import time_estimate, timing_key
    runs = plan_runs(survey_blend=20)
    keys = {timing_key(r) for r in runs}
    a = [r for r in runs if r.config == "amlid-rgb" and r.model == "yolo26s"][0]
    b = [r for r in runs if r.config == "amlid-b20" and r.model == "yolo26s"][0]
    assert timing_key(a) == timing_key(b)                              # same model, dataset, size and batch
    rep = [r for r in runs if r.part == "replication"][0]
    head_s = [r for r in runs if r.config == "suland-rgb" and r.part == "headline"][0]
    assert timing_key(rep) == timing_key(head_s)                       # one class or two: same cost
    assert len(keys) == 6                                              # s AMLID, s SULAND, m, P2, 1280 AMLID, 1280 SULAND
    est = time_estimate(runs, {k: 36.0 for k in keys})                 # 36 s an epoch, 100 epochs: 1 h a run
    assert est.columns.tolist() == ["run", "part", "epochs", "epoch_seconds", "hours", "cumulative_hours"]
    assert est.hours.tolist() == [1.0] * len(runs) and est.cumulative_hours.iloc[-1] == len(runs)
    assert est.attrs["total_hours_by_cuts"] == {0: len(runs), 1: len(runs) - 3, 2: len(runs) - 6,
                                                3: len(runs) - 6 - 18}
    import pytest
    with pytest.raises(KeyError):
        time_estimate(runs, {})


def test_timing_plan_counts_shift_runs_before_the_blend_is_known():
    plain, timing, later = plan_runs(None), plan_runs(None, for_timing=True), plan_runs(survey_blend=20)
    assert "shifts" not in {r.part for r in plain}                    # training still waits for the blend
    assert [r.name for r in timing] == [r.name for r in later]          # the estimate covers every run
    assert [r.name for r in plan_runs(None, cuts=3, for_timing=True)] == [r.name for r in plan_runs(20, cuts=3)]
