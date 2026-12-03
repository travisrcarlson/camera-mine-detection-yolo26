# %% [markdown]
# # 02 Train YOLO26 and export its predictions (Colab GPU)
#
# YOLO26 (Ultralytics 8.4.226, AGPL-3.0) is an external comparison for Project 7x, not part of its
# system. This notebook trains every run of the plan (notebook 01 prints it) in order, from
# COCO-pretrained weights, with Ultralytics saving a checkpoint each epoch, so a run resumes after a
# disconnect: run the notebook again and finished runs are skipped. After each run's first epoch it
# prints that epoch's time and the time left, so the total can be checked against the month's Colab
# units before it is spent; if the runs will not fit, raise `CUTS` below (the ablations go first, then
# YOLO26m, then the shift models) and run the notebook again.
#
# Each trained model predicts, at a confidence floor of 0.001 and with the default head (one-to-many
# with NMS), on its validation frames (for the thresholds) and on every test set; the SULAND-trained
# headline models also predict with `nms=False` (the one-to-one head) as a disclosed real-time variant.
# The predictions go to the main repository's `outputs/yolo/`, where its notebooks 05 and 07 score
# them with the CNN's measure. The replication's mAP@50 on Italy's test split and the US sequences is
# set beside the published YOLO26s row.
#
# Outputs (this repository's outputs folder): `runs/<run>/` (Ultralytics' `args.yaml`, `results.csv`
# and weights, and `done.json`), `predictions/<run>.csv.gz`, `replication.json`, `versions.json` and
# `runs.csv`.

# %%
import os, sys, subprocess
from pathlib import Path
if "google.colab" in sys.modules:                      # Colab: clone this repository once per session
    _here = Path("/content/camera-mine-detection-yolo26")
    if not _here.exists():
        subprocess.run(["git", "clone", "-q", "https://github.com/travisrcarlson/camera-mine-detection-yolo26",
                        str(_here)], check=True)
    os.chdir(_here)
_root = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "yolo26tools").is_dir())
sys.path.insert(0, str(_root))
from yolo26tools.data import environment
ENV = environment()
SMOKE, DATA, OUT, MAIN_OUT, WORK = (ENV[k] for k in ("SMOKE", "DATA", "OUT", "MAIN_OUT", "WORK"))
print(f"smoke: {SMOKE}; data: {DATA}; outputs: {OUT}\nmain repository's outputs: {MAIN_OUT}; datasets: {WORK}")

# %% [markdown]
# ## Ultralytics, and the GPU check
# Ultralytics is installed at the pinned version on top of Colab's own PyTorch, which must stay as it is:
# the cell stops if the install changed it. Ultralytics' anonymous usage reporting is turned off.

# %%
import importlib.metadata as _md
import torch

_torch_before = torch.__version__
if ENV["IN_COLAB"]:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(_root / "requirements.txt")], check=True)
    assert _md.version("torch") == _torch_before.split("+")[0] or _md.version("torch") == _torch_before, \
        f"installing Ultralytics changed PyTorch ({_torch_before} to {_md.version('torch')}): restart the runtime"
import ultralytics
from ultralytics import YOLO, settings

assert ultralytics.__version__ == "8.4.226", f"Ultralytics {ultralytics.__version__}; this comparison pins 8.4.226"
settings.update({"sync": False})
if torch.cuda.is_available():                         # the G4's RTX PRO 6000 Blackwell is sm_120
    cap = torch.cuda.get_device_capability(0)
    arch = f"sm_{cap[0]}{cap[1]}"
    print(torch.cuda.get_device_name(0), arch, "| this PyTorch has kernels for", torch.cuda.get_arch_list())
    assert arch in torch.cuda.get_arch_list(), f"this PyTorch build has no kernels for {arch}"
    DEVICE = 0
else:
    print("No GPU: a CPU run" + (" (smoke mode)" if SMOKE else ""))
    DEVICE = "cpu"
import platform
VERSIONS = {"python": platform.python_version(), "ultralytics": ultralytics.__version__, "torch": torch.__version__,
            "cuda_build": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"}
print(VERSIONS)

# %% [markdown]
# ## Settings
# `CUTS`: how many parts of the cut order to leave out (0 none; 1 the ablations; 2 also YOLO26m; 3 also
# the shift models). `CACHE`: Ultralytics' image cache, off as published; `"ram"` is faster where the
# runtime's memory allows (Ultralytics warns that it may make training slightly less reproducible).

# %%
CUTS = 0
CACHE = False
WORKERS = 2 if SMOKE else min(8, os.cpu_count() or 2)
CONF = 0.001                                           # the confidence floor of every exported box
PRED_BATCH = 1 if SMOKE else 16                    # 1 in smoke mode: a CPU runtime with little memory
PUBLISHED = {"source": "Lekhak et al., arXiv:2607.28996 (SULAND v2), YOLO26s row",
             "italy_test_map50": 0.888, "usa_map50": 0.315, "usa_recall": 0.188}

# %%
import dataclasses
import json
import shutil
import time

import pandas as pd

from yolo26tools.data import (LocalZip, RemoteZip, SULAND_IMAGES_URL, ensure_amlid, ensure_suland_images,
                              extract_frames, read_main_outputs)
from yolo26tools.export import write_predictions
from yolo26tools.predict import predict_set
from yolo26tools.prepare import build_dataset, dataset_dir, run_config, trainable
from yolo26tools.runs import plan_runs, train_state
from yolo26tools.sets import eval_sets

TABLES = read_main_outputs(MAIN_OUT)
AMLID_ROOT = ensure_amlid(DATA)
SULAND_ZIP = RemoteZip(SULAND_IMAGES_URL) if SMOKE else LocalZip(ensure_suland_images(DATA))
ROOTS = {"amlid": AMLID_ROOT,
         "suland": extract_frames(TABLES["suland"][0].frame_id, SULAND_ZIP, WORK / "suland_frames")}
RUNS_DIR, PRED_DIR, YOLO_DIR = OUT / "runs", OUT / "predictions", MAIN_OUT / "yolo"
for d in (RUNS_DIR, PRED_DIR, YOLO_DIR):
    d.mkdir(parents=True, exist_ok=True)
(OUT / "versions.json").write_text(json.dumps(VERSIONS, indent=2))

RUNS = plan_runs(TABLES["survey_blend"], CUTS)
if SMOKE:                                              # one epoch on a few frames: every kind of run once
    keep = {"yolo26s-2cls-suland-rgb-seed42", "yolo26s-amlid-rgb-seed0", "yolo26s-suland-rgb-seed0",
            "yolo26s-p2-amlid-rgb-seed0"}
    RUNS = [dataclasses.replace(r, epochs=1, batch=4) for r in RUNS if r.name in keep]
SKIPPED = [r.name for r in RUNS if not trainable(r, TABLES)]
RUNS = [r for r in RUNS if r.name not in SKIPPED]
print(len(RUNS), "runs:", [r.name for r in RUNS])
if SKIPPED:
    print("no items in training or validation frames, skipped as the CNN's runs are:", SKIPPED)

# %% [markdown]
# ## Training
# A run that has finished (its `done.json`, or its best weights and a row per epoch) is skipped; one
# with a `last.pt` resumes with its own saved arguments; a new one starts from the COCO-pretrained
# weights (the P2 model is built from its YAML and takes the matching weights of `yolo26s.pt`).

# %%
def _first_epoch(name):
    def report(trainer):
        if trainer.epoch == trainer.start_epoch:
            left = trainer.epochs - trainer.epoch - 1
            print(f"{name}: one epoch {trainer.epoch_time:.0f} s; about {trainer.epoch_time * left / 3600:.2f} h "
                  f"more for the other {left} epochs", flush=True)
    return report


def train(run) -> Path:
    """Train (or resume, or skip) a run; returns its best weights."""
    run_dir = RUNS_DIR / run.name
    best = run_dir / "weights" / "best.pt"
    state = train_state(run_dir, run.epochs)
    if state == "done":
        print(f"{run.name}: trained already")
        return best
    yaml = build_dataset(run, TABLES, ROOTS, WORK)
    start = time.time()
    if state == "partial":
        model = YOLO(str(run_dir / "weights" / "last.pt"))
        model.add_callback("on_fit_epoch_end", _first_epoch(run.name))
        model.train(resume=True)
    else:
        model = YOLO(run.weights)
        if run.pretrained:
            model = model.load(run.pretrained)
        model.add_callback("on_fit_epoch_end", _first_epoch(run.name))
        model.train(data=str(yaml), epochs=run.epochs, imgsz=run.imgsz, batch=run.batch, seed=run.seed,
                    deterministic=True, project=str(RUNS_DIR), name=run.name, exist_ok=True, workers=WORKERS,
                    device=DEVICE, cache=CACHE)
    (run_dir / "done.json").write_text(json.dumps({**dataclasses.asdict(run), "seconds_this_session":
                                                   round(time.time() - start), "versions": VERSIONS}, indent=2))
    return best

# %% [markdown]
# ## Predictions
# Every set of the run's configuration (only its own dataset's sets for the replication, YOLO26m and the
# ablations), each frame size at its own image size; one gzipped CSV per run and head, written to this
# repository's `predictions/` and copied to the main repository's `outputs/yolo/`.

# %%
def export(run, best: Path, head: str = "nms") -> Path:
    path = PRED_DIR / (f"{run.name}.csv.gz" if head == "nms" else f"{run.name}-{head}.csv.gz")
    if not path.exists():
        detector = YOLO(str(best))
        config = run_config(run, TABLES["survey_blend"])
        own = run.same_dataset_only or head != "nms"
        parts = [predict_set(detector, s, ROOTS[s.dataset], CONF, PRED_BATCH, DEVICE, head, config=run.config,
                             seed=run.seed, model=run.model)
                 for s in eval_sets(config, run.imgsz, TABLES["amlid"], TABLES["suland"], TABLES["specs"], own)]
        df = pd.concat(parts, ignore_index=True)
        write_predictions(df, path)
        print(f"{path.name}: {len(df):,} boxes on {df.frame_id.nunique():,} frames, sets {sorted(df.test_set.unique())}")
    shutil.copyfile(path, YOLO_DIR / path.name)
    return path


def replication_metrics(run, best: Path) -> dict:
    """Ultralytics' own validation of the replication on Italy's test split and the US sequences."""
    folder, out = dataset_dir(WORK, run), {}
    detector = YOLO(str(best))
    for key, yaml in (("italy_test", "data.yaml"), ("usa", "data_usa.yaml")):
        m = detector.val(data=str(folder / yaml), split="test", imgsz=run.imgsz, batch=run.batch, device=DEVICE,
                         plots=False, project=str(RUNS_DIR / run.name), name=f"val-{key}", exist_ok=True)
        out[key] = {"map50": float(m.box.map50), "map50_95": float(m.box.map), "precision": float(m.box.mp),
                    "recall": float(m.box.mr)}
    result = {"run": run.name, "ours": out, "published": PUBLISHED}
    (OUT / "replication.json").write_text(json.dumps(result, indent=2))
    return result

# %% [markdown]
# ## Run the plan

# %%
for run in RUNS:
    best = train(run)
    export(run, best)
    for head in run.variants:
        export(run, best, head)
    if run.part == "replication":
        r = replication_metrics(run, best)
        print("replication (ours against published):", {k: round(v["map50"], 3) for k, v in r["ours"].items()},
              "| published mAP@50: Italy", PUBLISHED["italy_test_map50"], "US", PUBLISHED["usa_map50"])

# %% [markdown]
# ## Summary
# Training time and the best validation mAP@50 from each run's `results.csv` (Ultralytics' own measure on
# the validation frames; the comparison itself is made in the main repository's notebook 05).

# %%
rows = []
for run in RUNS:
    res = RUNS_DIR / run.name / "results.csv"
    r = pd.read_csv(res) if res.exists() else pd.DataFrame()
    r.columns = [c.strip() for c in r.columns]
    rows.append({"run": run.name, "part": run.part, "epochs": len(r),
                 "train_hours": round(float(r["time"].iloc[-1]) / 3600, 2) if "time" in r and len(r) else None,
                 "best_val_map50": round(float(r["metrics/mAP50(B)"].max()), 3) if "metrics/mAP50(B)" in r else None,
                 "predictions": ", ".join(sorted(p.name for p in PRED_DIR.glob(f"{run.name}*.csv.gz")))})
SUMMARY = pd.DataFrame(rows)
SUMMARY.to_csv(OUT / "runs.csv", index=False)
print(SUMMARY.to_string(index=False))
