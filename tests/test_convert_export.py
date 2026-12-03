import gzip
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tests.main_reader import OPTIONAL_COLUMNS, PRED_COLUMNS as MAIN_COLUMNS, read_predictions
from yolo26tools.convert import flat_name, items_to_yolo_lines, write_data_yaml, write_dataset
from yolo26tools.data import LocalZip, extract_frames
from yolo26tools.export import PRED_COLUMNS, frame_lookup, prediction_rows, write_predictions


def _items(rows):
    return pd.DataFrame(rows, columns=["frame_id", "x1", "y1", "x2", "y2", "category"])


def _rows(**kw):
    base = dict(frame_id="a/b.jpg", head="nms", tile="none", config="amlid-rgb", seed=0, model="yolo26s",
                test_set="amlid-test")
    base.update(kw)
    return base


def test_yolo_lines_normalised_and_clipped():
    it = _items([["f", 10, 20, 30, 60, "AP-metal"],          # inside the frame
                 ["f", -10, 500, 20, 530, "AT-plastic"],     # clipped at the left and bottom edges
                 ["f", 700, 10, 720, 20, "AP-metal"]])       # wholly outside: dropped
    lines = items_to_yolo_lines(it, width=640, height=512, single_class=True)
    assert len(lines) == 2
    c, cx, cy, w, h = lines[0].split()
    assert c == "0"
    assert [float(cx), float(cy), float(w), float(h)] == pytest.approx([20 / 640, 40 / 512, 20 / 640, 40 / 512], abs=1e-6)
    _, cx, cy, w, h = map(float, lines[1].split())           # x 0..20, y 500..512 after clipping
    assert [cx, cy, w, h] == pytest.approx([10 / 640, 506 / 512, 20 / 640, 12 / 512], abs=1e-6)
    for line in lines:
        assert all(0.0 <= float(v) <= 1.0 for v in line.split()[1:])


def test_single_class_maps_to_zero():
    it = _items([["f", 0, 0, 10, 10, "PFM-1"], ["f", 20, 20, 40, 40, "PMA-2"]])
    assert [line.split()[0] for line in items_to_yolo_lines(it, 100, 100, single_class=True)] == ["0", "0"]
    two = items_to_yolo_lines(it, 100, 100, single_class=False, class_map={"PFM-1": 0, "PMA-2": 1})
    assert [line.split()[0] for line in two] == ["0", "1"]
    with pytest.raises(ValueError):
        items_to_yolo_lines(it, 100, 100, single_class=False)                     # two classes need a map
    with pytest.raises(KeyError):
        items_to_yolo_lines(it, 100, 100, single_class=False, class_map={"PFM-1": 0})


def test_prediction_rows_schema(tmp_path):
    rows = prediction_rows(np.array([[1.0, 2.0, 11.0, 22.0], [5, 5, 9, 9]]), np.array([0.9, 0.0015]),
                           np.array([0.0, 1.0]), **_rows())
    assert len(rows) == 2 and list(rows[0]) == PRED_COLUMNS
    assert PRED_COLUMNS == MAIN_COLUMNS + OPTIONAL_COLUMNS
    path = write_predictions(rows, tmp_path / "run.csv.gz")
    with gzip.open(path, "rt") as f:                                              # gzipped, as named
        assert f.readline().strip() == ",".join(PRED_COLUMNS)
    df = read_predictions(path)                                                    # the main repository's reader
    assert df.columns.tolist() == MAIN_COLUMNS + OPTIONAL_COLUMNS
    assert df.frame_id.tolist() == ["a/b.jpg", "a/b.jpg"] and df.cls.tolist() == [0, 1] and df.seed.tolist() == [0, 0]
    assert df.conf.tolist() == pytest.approx([0.9, 0.0015]) and df.x2.iloc[0] == pytest.approx(11.0)
    assert df.model.tolist() == ["yolo26s"] * 2 and df.test_set.tolist() == ["amlid-test"] * 2
    assert df["head"].iloc[0] == "nms" and df.tile.iloc[0] == "none" and df.config.iloc[0] == "amlid-rgb"


def test_prediction_rows_checks_lengths_and_allows_none():
    assert prediction_rows(np.zeros((0, 4)), np.zeros(0), np.zeros(0), **_rows()) == []
    with pytest.raises(ValueError):
        prediction_rows(np.zeros((2, 4)), np.zeros(1), np.zeros(2), **_rows())
    with pytest.raises(ValueError):
        prediction_rows(np.zeros((2, 3)), np.zeros(2), np.zeros(2), **_rows())


def test_empty_predictions_file_reads_back(tmp_path):
    df = read_predictions(write_predictions([], tmp_path / "none.csv.gz"))
    assert len(df) == 0 and df.columns.tolist() == MAIN_COLUMNS + OPTIONAL_COLUMNS


def test_frame_lookup_matches_given_and_absolute_paths(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    look = frame_lookup({"img/a.jpg": "Jan/a.jpg", str(tmp_path / "img" / "b.jpg"): "Jan/b.jpg"})
    assert look("img/a.jpg") == "Jan/a.jpg"
    assert look(str(Path("img/a.jpg").absolute())) == "Jan/a.jpg"
    assert look(str(tmp_path / "img" / "b.jpg")) == "Jan/b.jpg"
    with pytest.raises(KeyError):
        look("img/c.jpg")


def _frames_on_disk(tmp_path):
    root = tmp_path / "src"
    (root / "Jan" / "a").mkdir(parents=True)
    for n in ("1.jpg", "2.jpg", "3.jpg"):
        (root / "Jan" / "a" / n).write_bytes(b"jpg" + n.encode())
    frames = pd.DataFrame({"frame_id": ["Jan/a/1.jpg", "Jan/a/2.jpg", "Jan/a/3.jpg"], "split": ["train", "val", "test"],
                           "width": [100] * 3, "height": [50] * 3})
    return root, frames


def test_write_dataset_links_images_and_writes_labels(tmp_path):
    root, frames = _frames_on_disk(tmp_path)
    items = _items([["Jan/a/1.jpg", 10, 10, 20, 20, "AP-metal"]])
    yaml = write_dataset(frames, items, root, tmp_path / "ds", {"train": "train", "val": "val"}, single_class=True)
    text = yaml.read_text()
    assert f'path: "{(tmp_path / "ds").as_posix()}"' in text
    assert "train: images/train" in text and "val: images/val" in text and "  0: mine" in text and "test:" not in text
    img = tmp_path / "ds" / "images" / "train" / flat_name("Jan/a/1.jpg")
    assert flat_name("Jan/a/1.jpg") == "Jan__a__1.jpg" and img.read_bytes() == b"jpg1.jpg"
    assert (tmp_path / "ds" / "labels" / "train" / "Jan__a__1.txt").read_text() == "0 0.150000 0.300000 0.100000 0.200000\n"
    assert (tmp_path / "ds" / "labels" / "val" / "Jan__a__2.txt").read_text() == ""     # a frame with no items
    assert not (tmp_path / "ds" / "images" / "test").exists()                          # split not asked for
    again = write_dataset(frames, items, root, tmp_path / "ds", {"train": "train", "val": "val"}, single_class=True)
    assert again == yaml                                                                 # a second call is harmless


def test_write_dataset_two_classes_and_extra_yaml(tmp_path):
    root, frames = _frames_on_disk(tmp_path)
    items = _items([["Jan/a/1.jpg", 10, 10, 20, 20, "PMA-2"]])
    yaml = write_dataset(frames, items, root, tmp_path / "ds", {"train": "train", "val": "val", "test": "test"},
                         single_class=False, class_map={"PFM-1": 0, "PMA-2": 1}, mode="copy")
    text = yaml.read_text()
    assert "test: images/test" in text and "  0: PFM-1" in text and "  1: PMA-2" in text
    assert not (tmp_path / "ds" / "images" / "train" / "Jan__a__1.jpg").is_symlink()   # copied
    assert (tmp_path / "ds" / "labels" / "train" / "Jan__a__1.txt").read_text().startswith("1 ")
    other = write_data_yaml(tmp_path / "ds", {"train": "images/train", "val": "images/val", "test": "images/test"},
                            {0: "PFM-1", 1: "PMA-2"}, "data_other.yaml")
    assert other.name == "data_other.yaml" and "test: images/test" in other.read_text()


def test_write_dataset_missing_image_names_the_frame(tmp_path):
    root, frames = _frames_on_disk(tmp_path)
    (root / "Jan" / "a" / "2.jpg").unlink()
    with pytest.raises(FileNotFoundError, match="Jan/a/2.jpg"):
        write_dataset(frames, _items([]), root, tmp_path / "ds", {"train": "train", "val": "val"}, single_class=True)


def test_extract_frames_writes_members_once(tmp_path):
    archive = tmp_path / "x.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("SULAND_images/a/1.jpg", b"one")
        z.writestr("SULAND_images/a/2.jpg", b"two")
    dest = extract_frames(["SULAND_images/a/1.jpg", "SULAND_images/a/2.jpg"], LocalZip(archive), tmp_path / "out")
    assert (dest / "SULAND_images" / "a" / "2.jpg").read_bytes() == b"two"
    (dest / "SULAND_images" / "a" / "1.jpg").write_bytes(b"kept")
    extract_frames(["SULAND_images/a/1.jpg"], LocalZip(archive), tmp_path / "out")        # present: not rewritten
    assert (dest / "SULAND_images" / "a" / "1.jpg").read_bytes() == b"kept"
    with pytest.raises(ValueError):
        extract_frames(["../escape.jpg"], LocalZip(archive), tmp_path / "out")             # stays inside dest


def test_prediction_frame_matches_rows(tmp_path):
    from yolo26tools.export import prediction_frame
    boxes, conf, cls = np.array([[1.0, 2.0, 11.0, 22.0], [5, 5, 9, 9]]), np.array([0.9, 0.0015]), np.array([0.0, 1.0])
    df = prediction_frame(boxes, conf, cls, **_rows())
    assert df.columns.tolist() == PRED_COLUMNS
    pd.testing.assert_frame_equal(df, pd.DataFrame(prediction_rows(boxes, conf, cls, **_rows())), check_dtype=False)
    assert len(prediction_frame(np.zeros((0, 4)), np.zeros(0), np.zeros(0), **_rows())) == 0
    back = read_predictions(write_predictions(pd.concat([df, df]), tmp_path / "two.csv.gz"))
    assert len(back) == 4 and back.conf.tolist() == pytest.approx([0.9, 0.0015, 0.9, 0.0015])


def test_yolo_lines_read_back_to_pixel_boxes():
    from yolo26tools.convert import yolo_lines_to_boxes
    it = _items([["f", 10.5, 20.25, 30, 60, "AP-metal"], ["f", 630, 500, 650, 530, "AP-metal"]])
    back = yolo_lines_to_boxes(items_to_yolo_lines(it, 640, 512), 640, 512)
    assert back.columns.tolist() == ["cls", "x1", "y1", "x2", "y2"] and back.cls.tolist() == [0, 0]
    assert back.iloc[0, 1:].tolist() == pytest.approx([10.5, 20.25, 30, 60], abs=0.01)
    assert back.iloc[1, 1:].tolist() == pytest.approx([630, 500, 640, 512], abs=0.01)     # as clipped
    assert len(yolo_lines_to_boxes([], 640, 512)) == 0
