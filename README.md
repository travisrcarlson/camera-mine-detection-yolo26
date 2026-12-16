# YOLO26 comparison for camera mine detection (Project 7x)

This repository runs **YOLO26 (Ultralytics)** as an external comparison for Project 7x, a camera-based
detector of surface-laid landmines built for the capstone of a Master of Science in Artificial
Intelligence (Udacity Institute of AI & Technology, degree awarded by Woolf). The system itself, Travis
Carlson's own tile classifier with its survey and vehicle uses, lives in the main repository,
[`camera-mine-detection-project`](https://github.com/travisrcarlson/camera-mine-detection-project).
YOLO26 is not part of that system: it is a disclosed comparison that shows whether moving the camera
(drone to ground, ground to drone, and AMLID's altitude, season and time-of-day shifts) also hurts a
modern detector.

**Licence.** This repository uses Ultralytics YOLO, which is licensed under the GNU Affero General
Public License v3.0, and is itself licensed under AGPL-3.0 (see [`LICENSE`](LICENSE)). It is kept apart
from the main repository, which never imports Ultralytics and reads only the predictions exported here.

Neither repository ever says that ground is clear or safe. Scores on these public datasets are not field
performance.

## What it does

- **Datasets.** Reads the main repository's split files, so YOLO26 trains, validates and is tested on
  exactly the frames the CNN uses, and converts the boxes to YOLO labels (one class, "mine", as the CNN
  sees them; two classes, PFM-1 and PMA-2, for the replication). Labels are read back and checked
  against the boxes they came from.
- **Runs**, in this order, all from COCO-pretrained weights:
  1. the replication of the published SULAND v2 row: YOLO26s, two classes, `imgsz=640`, 100 epochs,
     batch 16, seed 42 (Lekhak et al., [arXiv:2607.28996](https://arxiv.org/abs/2607.28996), report
     0.888 mAP@50 on Italy's test split and 0.315 on the US sequences);
  2. the headline: YOLO26s, one class, seeds 0, 1 and 2, on AMLID's RGB, 20% and thermal blends
     (`imgsz=640`, the frames' own width) and on SULAND Italy (`imgsz=640`);
  3. YOLO26s on AMLID's shift pairs (altitude, season, time of day) at the survey blend the main
     repository chooses;
  4. YOLO26m on AMLID RGB;
  5. the ablations: the P2 small-object head and `imgsz=1280` on AMLID RGB, and `imgsz=1280` on SULAND.
- **Predictions.** Each model predicts at a confidence floor of 0.001 with the default head (one-to-many
  with NMS) on its validation frames, which set the thresholds, and on every test set of its
  configuration; the SULAND-trained headline models also predict with `nms=False` (the one-to-one head)
  as a disclosed real-time variant. For the drone–ground moves, each test set is predicted twice: as
  filmed (the training's network pixels per camera pixel) and rescaled so that the items' median size
  matches training. Boxes come back in the frame's own pixels and are written as gzipped CSV, one file
  per run and head, in the schema of the main repository's `minespot.yolo_io.read_predictions`.

## How to run (Colab)

Run the main repository's notebook 01 first (and its notebook 02 before the shift runs): this
repository reads `MyDrive/camera-mine-detection/outputs/splits/`, `tile_specs.json` and
`survey_blend.json` from there, and writes its predictions to `MyDrive/camera-mine-detection/outputs/yolo/`,
where the main repository's notebooks 05 and 07 read them. Its own outputs go to
`MyDrive/camera-mine-detection-yolo26/outputs`.

| Notebook | Where | What it does |
|---|---|---|
| `01_prepare` | Colab, CPU | Reads the main repository's outputs, fetches and checks both datasets (MD5 and SHA-256), writes and checks every dataset folder, and prints the plan with the sets and image sizes each run predicts on (`plan.csv`, `prepare_summary.json`) |
| `02_train_export` | Colab, GPU | Installs Ultralytics 8.4.226 on Colab's own PyTorch (and stops if that changed it), checks the GPU, trains the runs in order with a checkpoint each epoch, exports the predictions, and sets the replication's mAP beside the published row (`runs/`, `predictions/`, `replication.json`, `versions.json`, `runs.csv`) |

- **Budget.** Run notebook 02 first with `TIME_ONLY = True` (or the environment variable `TIME_ONLY=1`):
  it trains one epoch of each kind of run (a model, dataset, image size and batch; in `runs/timing/`, which
  can be deleted after), prints the hours of every run and the total for each number of cuts, and stops
  (`time_estimate.csv`). If the runs will not fit, set `CUTS` at the top of notebook 02 and run it again
  with `TIME_ONLY = False`: 1 leaves out the ablations, 2 also YOLO26m, 3 also the shift models. The
  replication and the headline are never cut. Finished runs are skipped, interrupted ones resume from
  their last epoch, and a new session rebuilds the dataset folders on the runtime's disk before using them.
- **A run that will not resume.** If a session ended while Ultralytics was writing a checkpoint, the run's
  `last.pt` may be damaged: delete that run's folder under `runs/` and run the notebook again to start
  the run afresh.
- **Image cache.** `CACHE = False` as published. `"ram"` speeds up SULAND's epochs where the runtime has
  the memory (about 1 MB per training frame at `imgsz=640`); Ultralytics warns that it may make training
  slightly less reproducible.
- **What to copy back** into this repository's `outputs/`: `runs/<run>/args.yaml` and `results.csv` for
  every run (the weights stay on Drive unless they are wanted here), `predictions/`, `replication.json`,
  `versions.json`, `runs.csv`, `time_estimate.csv`, `plan.csv` and `prepare_summary.json`.

### Locally, and the smoke runs

```bash
python -m pip install -r requirements.txt
python -m pytest -q                               # the helpers' tests (no Ultralytics needed)
SMOKE=1 python tools/run_smoke.py 01_prepare      # needs the main repository's smoke outputs beside this one
SMOKE=1 python tools/run_smoke.py 02_train_export # needs Ultralytics; one epoch of four runs on CPU
python tools/build_notebooks.py                   # rebuild notebooks/*.ipynb from notebooks/src/*.py
```

Smoke mode reads the main repository's `outputs/smoke/` (or the folder in `MAIN_OUT`), AMLID from `data/`
(or `YOLO_DATA` or `MINESPOT_DATA`), and a few SULAND frames from Hugging Face by HTTP range requests.
Its numbers mean nothing; it shows that the code runs end to end.

## Data and licences

- **AMLID** (Gallagher and Oughton, [arXiv:2512.18738](https://arxiv.org/abs/2512.18738)), Zenodo record
  [18001447](https://zenodo.org/records/18001447), CC BY 4.0.
- **SULAND v2** (Lekhak et al., [arXiv:2607.28996](https://arxiv.org/abs/2607.28996)), Hugging Face
  [`SagarLekhak/SULAND_v2_RGB_Surface_Landmine_Dataset`](https://huggingface.co/datasets/SagarLekhak/SULAND_v2_RGB_Surface_Landmine_Dataset)
  at revision `36f054cd593804decac44666a7c721b2106b7cff`, CC BY 4.0.
- **Ultralytics YOLO26** ([docs](https://docs.ultralytics.com/models/yolo26/)), version 8.4.226,
  AGPL-3.0; COCO-pretrained weights `yolo26s.pt` and `yolo26m.pt` as Ultralytics publishes them.
- The download, checksum and zip-reading helpers and the notebook builder are copied from the main
  repository.

Downloads are checked by size and checksum. After a passing failure (a server error, a refusal for too many
requests, a dropped or timed-out connection) they wait and try again, up to five times over about 12 minutes,
resuming where they stopped. SULAND's 16.7 GB image archive is copied first from a cache folder when one holds
it: `YOLO_CACHE` or `MINESPOT_CACHE` if set, else the main repository's `camera-mine-detection/cache/` on Drive
in Colab; Hugging Face is the fallback, and so is a cached copy that fails its SHA-256 check. Hugging Face
failed on 2026-12-07, so notebook 02 read a checked copy from Drive's cache, made from notebook 01's download:
the same archive, by its SHA-256.

The datasets, dataset folders and weights are not in this repository.

## Who did what

Claude (Anthropic) wrote the helpers, the notebooks and the tests from Travis Carlson's approved design,
and ran them on CPU (the smoke runs: one epoch on a few frames). Every graded run used Travis's own Colab
account and GPU budget and was started at his word, most of them by Claude in his browser, and Claude
copied their outputs back into `outputs/`. His runs are the ones committed and reported.

## Limits

- The comparison is asymmetric, and says so: YOLO26 starts from COCO-pretrained weights, the CNN from
  scratch.
- YOLO26 trains on whole frames at `imgsz=640` on AMLID (its frames are 640 × 512) rather than the
  `imgsz=1920` and 640-pixel tiles the design first assumed for 1920 × 1080 frames; `imgsz=1280` and
  the P2 head are the ablations.
- SULAND's frames are 1440 × 1920 (portrait), so at `imgsz=640` the SULAND-trained models see them at a
  third of their size, and an AMLID test as filmed is predicted at that same third.
