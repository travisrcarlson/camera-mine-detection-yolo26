"""Steps of notebook 02 that touch the Colab runtime's own disk, kept here so they can be tested.

A new Colab session starts with an empty runtime disk: a step that reads a dataset folder writes it
first, and a step that has finished is read back from its record rather than repeated.
"""
import json
from pathlib import Path

from yolo26tools.prepare import build_dataset


def replication_metrics(detector_factory, run, tables: dict, roots: dict, work, out_json, device, published: dict,
                        runs_dir) -> dict:
    """Ultralytics' own validation of the replication on Italy's test split and the US sequences, beside the
    published row; written to ``out_json`` once and read back after that."""
    out_json = Path(out_json)
    if out_json.exists():
        return json.loads(out_json.read_text())
    folder = build_dataset(run, tables, roots, work).parent
    detector, ours = detector_factory(), {}
    for key, name in (("italy_test", "data.yaml"), ("usa", "data_usa.yaml")):
        m = detector.val(data=str(folder / name), split="test", imgsz=run.imgsz, batch=run.batch, device=device,
                         plots=False, project=str(Path(runs_dir) / run.name), name=f"val-{key}", exist_ok=True)
        ours[key] = {"map50": float(m.box.map50), "map50_95": float(m.box.map), "precision": float(m.box.mp),
                     "recall": float(m.box.mr)}
    result = {"run": run.name, "ours": ours, "published": published}
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, indent=2))
    return result
