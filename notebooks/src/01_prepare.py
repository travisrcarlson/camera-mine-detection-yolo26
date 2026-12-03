# %% [markdown]
# # 01 Prepare YOLO26's datasets (CPU)
#
# YOLO26 (Ultralytics, AGPL-3.0) is an external comparison for Project 7x, not part of its system. This
# notebook needs neither Ultralytics nor a GPU. It reads the main repository's split files, tile specs
# and survey blend; fetches and checks both datasets; writes the YOLO dataset folder for every planned
# run; reads the labels back to check them against the boxes they came from; and prints the plan: each
# run, its part in the cut order, and the sets it predicts on, with their frame counts and image sizes.
# Run it once on a CPU runtime before spending GPU units in notebook 02, which writes the same folders
# again in its own session.
#
# Inputs: the main repository's `outputs/splits/*.csv` and `tile_specs.json` (its notebook 01) and, for
# the shift runs, `survey_blend.json` (its notebook 02).
# Outputs: `plan.csv` and `prepare_summary.json`.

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

# %%
import json

import pandas as pd

from yolo26tools.data import (LocalZip, RemoteZip, SULAND_IMAGES_URL, ensure_amlid, ensure_suland_images,
                              extract_frames, read_main_outputs)
from yolo26tools.prepare import build_dataset, check_labels, dataset_dir, dataset_frames, run_config, trainable
from yolo26tools.runs import CUT_ORDER, plan_runs
from yolo26tools.sets import eval_sets

TABLES = read_main_outputs(MAIN_OUT)
SURVEY_BLEND = TABLES["survey_blend"]
for name in ("amlid", "suland"):
    f, it = TABLES[name]
    print(f"{name}: {len(f):,} frames {f.groupby('split').size().to_dict()}, {len(it):,} items")
print("tile specs (median item size in pixels):", {k: v["median_px"] for k, v in TABLES["specs"].items()})
print("survey blend:", SURVEY_BLEND if SURVEY_BLEND is not None else "not chosen yet (the shift runs wait for it)")

# %% [markdown]
# ## Images
# AMLID is downloaded from Zenodo and checked against its MD5 before it is unpacked. SULAND's frames are
# written from its 16.7 GB archive, checked against its SHA-256; in smoke mode the few frames needed are
# read from the archive on Hugging Face by HTTP range requests.

# %%
AMLID_ROOT = ensure_amlid(DATA)
SULAND_ZIP = RemoteZip(SULAND_IMAGES_URL) if SMOKE else LocalZip(ensure_suland_images(DATA))
SULAND_ROOT = extract_frames(TABLES["suland"][0].frame_id, SULAND_ZIP, WORK / "suland_frames")
ROOTS = {"amlid": AMLID_ROOT, "suland": SULAND_ROOT}
print("AMLID images at", AMLID_ROOT, "| SULAND frames at", SULAND_ROOT)

# %% [markdown]
# ## The plan
# The runs in the order notebook 02 trains them. The design's cut order for YOLO26 is the reverse of the
# last three parts: the ablations go first, then YOLO26m, then the shift models; the replication and
# the headline are never cut.

# %%
PLANNED = plan_runs(SURVEY_BLEND)
RUNS = [r for r in PLANNED if trainable(r, TABLES)]
print("cut order:", " > ".join(CUT_ORDER))
print(pd.DataFrame([{"run": r.name, "part": r.part, "imgsz": r.imgsz, "epochs": r.epochs, "batch": r.batch,
                     "classes": 1 if r.single_class else 2, "heads": ", ".join(("nms",) + r.variants),
                     "items in training and validation": r in RUNS} for r in PLANNED]).to_string(index=False))
for r in PLANNED:
    if r not in RUNS:
        print(f"{r.name}: no items in its training or validation frames here; skipped, as the CNN's run is")

# %% [markdown]
# ## Dataset folders, and their labels read back
# One folder per configuration and class setting. Each label file is read back into pixel boxes and
# compared with the frame's items, clipped to the frame as the conversion does.

# %%
SUMMARY, DONE = {"runs": [r.name for r in RUNS], "datasets": {}}, set()
for run in RUNS:
    folder = dataset_dir(WORK, run)
    if folder.name in DONE:
        continue
    yaml = build_dataset(run, TABLES, ROOTS, WORK)
    frames, items, split_map, _ = dataset_frames(run, TABLES)
    check = check_labels(folder, frames, items, split_map)
    counts = {p.name: len(os.listdir(p)) for p in sorted((folder / "images").iterdir())}
    SUMMARY["datasets"][folder.name] = {"images": counts, **check, "yaml": yaml.name}
    print(f"{folder.name}: images {counts}; {check}")
    assert check["max_error_px"] <= 0.01, folder.name
    DONE.add(folder.name)

# %% [markdown]
# ## What each run predicts on
# The validation frames (for the thresholds) and each test set, with the image size to predict at: as
# filmed, the training's network pixels per camera pixel; rescaled, that scale times the training
# items' median size over the test items' (the main repository's tile specs).

# %%
PLAN = []
for run in RUNS:
    config = run_config(run, SURVEY_BLEND)
    for s in eval_sets(config, run.imgsz, TABLES["amlid"], TABLES["suland"], TABLES["specs"], run.same_dataset_only):
        PLAN.append({"run": run.name, "part": run.part, "set": s.name, "dataset": s.dataset, "frames": len(s.frames),
                     "items": len(s.items), "imgsz": ", ".join(str(v) for v in sorted(set(s.sizes.values())))})
PLAN = pd.DataFrame(PLAN)
PLAN.to_csv(OUT / "plan.csv", index=False)
print(PLAN.to_string(index=False))
SUMMARY["prediction_frames"] = int(PLAN.frames.sum())
(OUT / "prepare_summary.json").write_text(json.dumps(SUMMARY, indent=2))
print("written:", OUT / "plan.csv", "and", OUT / "prepare_summary.json")
