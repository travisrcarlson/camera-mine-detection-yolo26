"""Places, downloads and inputs for the comparison notebooks.

In Colab, data are unpacked to the runtime's own disk each session; this repository's outputs go to
``MyDrive/camera-mine-detection-yolo26/outputs``; the main repository's outputs (its split files, tile
specs and survey blend, and the folder ``yolo/`` that receives the predictions) are read from
``MyDrive/camera-mine-detection/outputs``. Elsewhere: ``data/`` (or YOLO_DATA, or MINESPOT_DATA),
``outputs/``, and the main repository's ``outputs/`` beside this one (or MAIN_OUT). Smoke mode (SMOKE=1)
uses the ``smoke/`` folders of both.

The download and checksum steps and the AMLID folder search are copied from the main repository
(``minespot/pipeline.py``, ``minespot/data/amlid.py`` and ``minespot/data/checks.py``), so the two
repositories fetch the same files the same way.
"""
import hashlib
import http.client
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

from yolo26tools.remotezip import LocalZip, RemoteZip  # noqa: F401  (re-exported for the notebooks)

ROOT = Path(__file__).resolve().parents[1]
DRIVE = Path("/content/drive/MyDrive")
MAIN_FOLDER, OWN_FOLDER = "camera-mine-detection", "camera-mine-detection-yolo26"

AMLID_URL = "https://zenodo.org/api/records/18001447/files/landmine_final%20-%20Copy.7z/content"
AMLID_MD5, AMLID_BYTES = "2d24d2acc7e67bf55d48a5f5c5d508fb", 2_023_555_007
SULAND_REPO = "SagarLekhak/SULAND_v2_RGB_Surface_Landmine_Dataset"
SULAND_REVISION = "36f054cd593804decac44666a7c721b2106b7cff"
SULAND_IMAGES_URL = f"https://huggingface.co/datasets/{SULAND_REPO}/resolve/{SULAND_REVISION}/SULAND_images.zip"
SULAND_IMAGES_SHA256 = "ab86c63758c0bc605fb0637ba8e896562281bd8155aaf32eda2f42fd45b2d425"
SULAND_IMAGES_BYTES = 16_674_324_895
_AMLID_TOP = ("Jan", "May", "elevation_test")


def environment(smoke: bool | None = None) -> dict:
    """SMOKE, IN_COLAB, ROOT, DATA, OUT, MAIN_OUT and WORK for this session (mounts Google Drive in Colab).

    WORK holds the dataset folders Ultralytics reads; it is on the runtime's own disk in Colab.
    """
    smoke = os.environ.get("SMOKE") == "1" if smoke is None else smoke
    in_colab = "google.colab" in sys.modules
    if in_colab:
        from google.colab import drive
        drive.mount("/content/drive")
        data, out, work = Path("/content/data"), DRIVE / OWN_FOLDER / "outputs", Path("/content/yolo_work")
        main_out = Path(os.environ.get("MAIN_OUT", DRIVE / MAIN_FOLDER / "outputs"))
    else:
        data = Path(os.environ.get("YOLO_DATA") or os.environ.get("MINESPOT_DATA") or ROOT / "data")
        out, work = ROOT / "outputs", ROOT / "outputs" / "work"
        main_out = Path(os.environ.get("MAIN_OUT", ROOT.parent / "camera-mine-detection-project" / "outputs"))
    if smoke:
        out, main_out, work = out / "smoke", main_out / "smoke", work / "smoke"
    for p in (data, out, work):
        p.mkdir(parents=True, exist_ok=True)
    return {"SMOKE": smoke, "IN_COLAB": in_colab, "ROOT": ROOT, "DATA": data, "OUT": out, "MAIN_OUT": main_out,
            "WORK": work}


def read_main_outputs(main_out) -> dict:
    """The main repository's split files, tile specs and survey blend (None until its notebook 02 has
    chosen it): {"amlid": (frames, items), "suland": (frames, items), "specs": {...}, "survey_blend": ...}."""
    main_out = Path(main_out)
    splits = main_out / "splits"
    names = ["amlid_frames", "amlid_items", "suland_frames", "suland_items"]
    missing = [n for n in names if not (splits / f"{n}.csv").exists()]
    if missing or not (main_out / "tile_specs.json").exists():
        raise FileNotFoundError(f"{main_out}: no split files ({', '.join(missing) or 'tile_specs.json'}); "
                                "run the main repository's notebook 01 first")
    t = {n: pd.read_csv(splits / f"{n}.csv", dtype={"frame_id": str}) for n in names}
    blend_file = main_out / "survey_blend.json"
    survey = json.loads(blend_file.read_text())["blend"] if blend_file.exists() else None
    return {"amlid": (t["amlid_frames"], t["amlid_items"]), "suland": (t["suland_frames"], t["suland_items"]),
            "specs": json.loads((main_out / "tile_specs.json").read_text()), "survey_blend": survey}


def file_digest(path, algorithm: str = "md5") -> str:
    """Hex digest of a file, read in 1 MB pieces."""
    h = hashlib.new(algorithm)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


DOWNLOAD_WAITS = (30, 60, 120, 240, 300)              # seconds before each new try after a passing failure


def _passing(e: Exception) -> bool:
    """A failure worth waiting out: too many requests, a server error, or a dropped or timed-out connection."""
    if isinstance(e, urllib.error.HTTPError):
        return e.code == 429 or e.code >= 500
    return isinstance(e, (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException))


def download(url: str, dest: Path, md5: str | None = None, sha256: str | None = None, size: int | None = None,
             waits=DOWNLOAD_WAITS) -> Path:
    """Download to ``dest`` (resuming a partial file when the size is known) and check the size and checksum.

    A file already there that passes the checks is kept as it is. A passing failure (see ``_passing``) is
    tried again after each of ``waits`` in turn, resuming where it stopped; any other failure is raised.
    """
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)

    def checked():
        return all(file_digest(dest, a) == w for a, w in (("md5", md5), ("sha256", sha256)) if w)
    if dest.exists() and (size is None or dest.stat().st_size == size) and checked():
        return dest
    if dest.exists() and (size is None or dest.stat().st_size >= size):
        dest.unlink()                                  # a finished file that fails its check is fetched again
    for wait in (*waits, None):
        have = dest.stat().st_size if dest.exists() and size is not None and dest.stat().st_size < size else 0
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(req, timeout=120) as r, \
                    open(dest, "ab" if have and r.status == 206 else "wb") as f:
                shutil.copyfileobj(r, f, length=8 << 20)
            break
        except Exception as e:
            if wait is None or not _passing(e):
                raise
            print(f"{url}: {e}; trying again in {wait} s")
            time.sleep(wait)
    if size is not None and dest.stat().st_size != size:
        raise IOError(f"{dest}: {dest.stat().st_size} bytes, expected {size}")
    if not checked():
        raise IOError(f"{dest}: the checksum does not match")
    return dest


def find_amlid_root(path) -> Path:
    """The folder holding Jan, May and elevation_test: the path itself or up to two folders below it."""
    level = [Path(path)]
    for _ in range(3):
        for cand in level:
            if any((cand / t).is_dir() for t in _AMLID_TOP):
                return cand
        level = sorted(c for p in level for c in p.iterdir() if c.is_dir())
    raise FileNotFoundError(f"no AMLID folders (Jan, May, elevation_test) in or below {path}")


def ensure_amlid(data: Path) -> Path:
    """AMLID unpacked under data/amlid (downloaded and checked first if needed); returns its root."""
    folder = Path(data) / "amlid"
    try:
        return find_amlid_root(folder)
    except (FileNotFoundError, OSError):
        pass
    archive = download(AMLID_URL, folder / "amlid.7z", md5=AMLID_MD5, size=AMLID_BYTES)
    if shutil.which("7z") is None:
        subprocess.run(["apt-get", "-qq", "install", "-y", "p7zip-full"], check=True)
    subprocess.run(["7z", "x", "-y", f"-o{folder / 'x'}", str(archive)], check=True, stdout=subprocess.DEVNULL)
    return find_amlid_root(folder)


def default_cache() -> Path | None:
    """A folder that may hold checked copies of the large downloads: YOLO_CACHE or MINESPOT_CACHE if set,
    else the main repository's camera-mine-detection/cache on Drive when Drive is mounted (Colab), else none."""
    for var in ("YOLO_CACHE", "MINESPOT_CACHE"):
        if os.environ.get(var):
            return Path(os.environ[var])
    main = DRIVE / MAIN_FOLDER
    return main / "cache" if main.is_dir() else None


def ensure_suland_images(data: Path, cache: Path | None = None) -> Path:
    """The 16.7 GB image archive on the runtime's disk (checked by SHA-256).

    When the runtime has no full copy, one in ``cache`` (``default_cache()`` if none is given) is copied
    first; Hugging Face is the fallback, and so is a cached copy that fails the check.
    """
    dest = Path(data) / "suland" / "SULAND_images.zip"
    cache = default_cache() if cache is None else Path(cache)
    cached = cache / dest.name if cache is not None else None
    if (cached is not None and cached.is_file() and cached.stat().st_size == SULAND_IMAGES_BYTES
            and not (dest.exists() and dest.stat().st_size == SULAND_IMAGES_BYTES)):
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"copying SULAND's archive from {cached}")
        shutil.copyfile(cached, dest)
    return download(SULAND_IMAGES_URL, dest, sha256=SULAND_IMAGES_SHA256, size=SULAND_IMAGES_BYTES)


def extract_frames(frame_ids, archive, dest) -> Path:
    """Write each frame from ``archive`` (anything with ``read(name)``) to ``dest / frame_id``, skipping
    frames already there; returns ``dest``, which then serves as the image root."""
    dest = Path(dest)
    base = dest.resolve()
    for fid in frame_ids:
        target = dest / fid
        if base not in (dest / fid).resolve().parents:
            raise ValueError(f"frame id {fid!r} points outside {dest}")
        if target.exists():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + ".part")
        tmp.write_bytes(archive.read(fid))
        tmp.replace(target)
    return dest
