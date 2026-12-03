"""The YOLO26 runs, in the order they run, and the parts that are cut first if the Colab units run short.

Order (design P7x, "The comparison: YOLO26" and "Compute plan"): first the replication of the
published SULAND v2 row (YOLO26s, two classes, ``imgsz=640``, 100 epochs, batch 16, seed 42), then the
headline (YOLO26s, one class, seeds 0-2, on AMLID's RGB, 20% and thermal blends and on SULAND Italy),
then YOLO26s on AMLID's shift pairs at the survey blend, then YOLO26m on AMLID, then the ablations
(the P2 head and ``imgsz=1280`` on AMLID; ``imgsz=1280`` on SULAND). The design's cut order for these
parts is the reverse: ablations, then YOLO26m, then the shift models; the headline and the replication
are never cut. Every run starts from COCO-pretrained weights, as published.
"""
from dataclasses import dataclass
from pathlib import Path

from yolo26tools.sets import CONFIGS, HEADLINE

CUT_ORDER = ("ablations", "yolo26m", "shifts")
SEEDS = (0, 1, 2)
EPOCHS, BATCH, IMGSZ = 100, 16, 640


@dataclass(frozen=True)
class Run:
    model: str                    # the label written with its predictions, such as "yolo26s"
    weights: str                  # what YOLO() is built from: a .pt file or a model .yaml
    config: str                   # the main repository's configuration name
    seed: int
    part: str
    imgsz: int = IMGSZ
    epochs: int = EPOCHS
    batch: int = BATCH
    single_class: bool = True
    pretrained: str | None = None  # weights loaded into a .yaml model (the P2 head)
    same_dataset_only: bool = False
    variants: tuple = ()          # extra heads to predict with on the same weights ("nms-free")

    @property
    def name(self) -> str:
        return f"{self.model}-{self.config}-seed{self.seed}"


def plan_runs(survey_blend=None, cuts: int = 0, for_timing: bool = False) -> list:
    """Every run in order, without the last ``cuts`` parts of the cut order; no shift runs until the
    survey blend is known, except ``for_timing`` (a run's cost does not depend on the blend)."""
    if not 0 <= cuts <= len(CUT_ORDER):
        raise ValueError(f"cuts must be 0 to {len(CUT_ORDER)}")
    cut = set(CUT_ORDER[:cuts])
    runs = [Run("yolo26s-2cls", "yolo26s.pt", "suland-rgb", 42, "replication", single_class=False,
                same_dataset_only=True)]
    for seed in SEEDS:
        for config in HEADLINE:
            runs.append(Run("yolo26s", "yolo26s.pt", config, seed, "headline",
                            variants=("nms-free",) if config == "suland-rgb" else ()))
    if survey_blend is not None or for_timing:
        shifts = [n for n in CONFIGS if n not in HEADLINE]
        runs += [Run("yolo26s", "yolo26s.pt", c, seed, "shifts") for seed in SEEDS for c in shifts]
    runs += [Run("yolo26m", "yolo26m.pt", "amlid-rgb", seed, "yolo26m", same_dataset_only=True) for seed in SEEDS]
    runs += [Run("yolo26s-p2", "yolo26s-p2.yaml", "amlid-rgb", 0, "ablations", pretrained="yolo26s.pt",
                 same_dataset_only=True),
             Run("yolo26s-1280", "yolo26s.pt", "amlid-rgb", 0, "ablations", imgsz=1280, same_dataset_only=True),
             Run("yolo26s-1280", "yolo26s.pt", "suland-rgb", 0, "ablations", imgsz=1280, same_dataset_only=True)]
    return [r for r in runs if r.part not in cut]


def _rows(results_csv: Path) -> int:
    if not results_csv.exists():
        return 0
    lines = [x for x in results_csv.read_text(encoding="utf-8").splitlines() if x.strip()]
    return max(0, len(lines) - 1)


def train_state(run_dir, epochs: int) -> str:
    """"done" (done.json written, or best weights and a row per epoch), "partial" (last.pt to resume
    from) or "new"."""
    run_dir = Path(run_dir)
    if (run_dir / "done.json").exists():
        return "done"
    if (run_dir / "weights" / "best.pt").exists() and _rows(run_dir / "results.csv") >= epochs:
        return "done"
    if (run_dir / "weights" / "last.pt").exists():
        return "partial"
    return "new"


def timing_key(run) -> tuple:
    """Runs that cost the same per epoch: one architecture (weights, and any weights loaded into it) on one
    dataset at one image size and batch; the class count and the seed do not change the cost."""
    return (run.weights, run.pretrained, CONFIGS[run.config].dataset, run.imgsz, run.batch)


def time_estimate(runs: list, epoch_seconds: dict):
    """Hours per run from one timed epoch of its kind (``epoch_seconds`` keyed by ``timing_key``), in run
    order with a running total; ``attrs["total_hours_by_cuts"]`` gives the total for 0 to 3 cuts."""
    import pandas as pd
    rows = [{"run": r.name, "part": r.part, "epochs": r.epochs, "epoch_seconds": float(epoch_seconds[timing_key(r)]),
             "hours": float(epoch_seconds[timing_key(r)]) * r.epochs / 3600} for r in runs]
    out = pd.DataFrame(rows, columns=["run", "part", "epochs", "epoch_seconds", "hours"])
    out["cumulative_hours"] = out.hours.cumsum()
    out.attrs["total_hours_by_cuts"] = {c: float(out[~out.part.isin(CUT_ORDER[:c])].hours.sum())
                                        for c in range(len(CUT_ORDER) + 1)}
    return out
