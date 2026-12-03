import pandas as pd

from yolo26tools.prepare import SULAND_CLASSES, build_dataset, dataset_dir
from yolo26tools.runs import Run


def _tables(tmp_path):
    root = tmp_path / "images"
    rows = [("s0", "train"), ("s1", "val"), ("s2", "test"), ("s3", "usa"), ("s4", "train")]
    for fid, _ in rows:
        (root / "v").mkdir(parents=True, exist_ok=True)
        (root / "v" / f"{fid}.jpg").write_bytes(b"x")
    frames = pd.DataFrame({"frame_id": [f"v/{f}.jpg" for f, _ in rows], "split": [s for _, s in rows],
                           "video": ["v"] * 5, "width": [1440] * 5, "height": [1920] * 5})
    items = pd.DataFrame({"frame_id": ["v/s0.jpg", "v/s1.jpg", "v/s2.jpg", "v/s3.jpg"], "x1": [10] * 4, "y1": [10] * 4,
                          "x2": [50] * 4, "y2": [50] * 4, "category": ["PMA-2", "PFM-1", "PFM-1", "PMA-2"]})
    empty_a = (frames.iloc[0:0].assign(blend=[]), items.iloc[0:0])
    return {"amlid": empty_a, "suland": (frames, items), "specs": {}, "survey_blend": None}, {"suland": root}


def test_one_class_dataset_holds_training_and_validation(tmp_path):
    tables, roots = _tables(tmp_path)
    run = Run("yolo26s", "yolo26s.pt", "suland-rgb", 0, "headline")
    yaml = build_dataset(run, tables, roots, tmp_path / "work")
    out = dataset_dir(tmp_path / "work", run)
    assert yaml == out / "data.yaml" and out.name == "suland-rgb-1cls"
    assert sorted(p.name for p in (out / "images" / "train").iterdir()) == ["v__s0.jpg", "v__s4.jpg"]
    assert [p.name for p in (out / "images" / "val").iterdir()] == ["v__s1.jpg"]
    assert not (out / "images" / "test").exists() and "test:" not in yaml.read_text()
    assert (out / "labels" / "train" / "v__s0.txt").read_text().startswith("0 ")


def test_replication_dataset_has_two_classes_test_and_us_yaml(tmp_path):
    tables, roots = _tables(tmp_path)
    run = Run("yolo26s-2cls", "yolo26s.pt", "suland-rgb", 42, "replication", single_class=False)
    yaml = build_dataset(run, tables, roots, tmp_path / "work")
    out = yaml.parent
    assert out.name == "suland-rgb-2cls" and SULAND_CLASSES == {"PFM-1": 0, "PMA-2": 1}
    text, usa = yaml.read_text(), (out / "data_usa.yaml").read_text()
    assert "test: images/test" in text and "  0: PFM-1" in text and "  1: PMA-2" in text
    assert "test: images/usa" in usa and "val: images/val" in usa
    assert (out / "labels" / "train" / "v__s0.txt").read_text().startswith("1 ")
    assert (out / "labels" / "test" / "v__s2.txt").read_text().startswith("0 ")
    assert (out / "labels" / "usa" / "v__s3.txt").read_text().startswith("1 ")


def test_check_labels_reads_back_and_catches_a_wrong_file(tmp_path):
    import pytest
    from yolo26tools.prepare import check_labels, dataset_frames
    tables, roots = _tables(tmp_path)
    run = Run("yolo26s-2cls", "yolo26s.pt", "suland-rgb", 42, "replication", single_class=False)
    yaml = build_dataset(run, tables, roots, tmp_path / "work")
    frames, items, split_map, _ = dataset_frames(run, tables)
    check = check_labels(yaml.parent, frames, items, split_map)
    assert check.pop("max_error_px") <= 0.002                                   # six decimals of a 1920-pixel side
    assert check == {"frames": 5, "labels": 4, "items": 4, "dropped_outside_frame": 0}
    (yaml.parent / "labels" / "train" / "v__s4.txt").write_text("0 0.5 0.5 0.1 0.1\n")   # a box the frame lacks
    with pytest.raises(AssertionError, match="v/s4.jpg"):
        check_labels(yaml.parent, frames, items, split_map)


def test_untrainable_run_is_reported_not_built(tmp_path):
    import pytest
    from yolo26tools.prepare import trainable
    from yolo26tools.sets import CONFIGS, eval_sets
    tables, roots = _tables(tmp_path)
    assert trainable(Run("yolo26s", "yolo26s.pt", "suland-rgb", 0, "headline"), tables)
    frames, items = tables["suland"]
    no_val_items = dict(tables, suland=(frames, items[items.frame_id != "v/s1.jpg"]))
    assert not trainable(Run("yolo26s", "yolo26s.pt", "suland-rgb", 0, "headline"), no_val_items)  # as the CNN
    no_train = dict(tables, suland=(frames[frames.split != "train"], items))
    assert not trainable(Run("yolo26s", "yolo26s.pt", "suland-rgb", 0, "headline"), no_train)
    no_train_items = dict(tables, suland=(frames, items[items.frame_id != "v/s0.jpg"]))
    assert not trainable(Run("yolo26s", "yolo26s.pt", "suland-rgb", 0, "headline"), no_train_items)
    with pytest.raises(ValueError, match="no training frames"):
        eval_sets(CONFIGS["suland-rgb"], 640, tables["amlid"], no_train["suland"], {"suland": {"median_px": 1.0}})
