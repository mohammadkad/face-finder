"""Paths, defaults and persistent settings (data/settings.json)."""
import json
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("FACEFINDER_DATA", BASE_DIR / "data"))
SETTINGS_FILE = DATA_DIR / "settings.json"
DB_PATH = DATA_DIR / "faces.db"
THUMB_DIR = DATA_DIR / "thumbs"
FACE_DIR = DATA_DIR / "faces"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".heic", ".heif"}

DEFAULTS = {
    # --- where things are ---------------------------------------------------
    "source_dirs": [],                          # folders to scan (sub-folders included)
    "people_dir": str(BASE_DIR / "people"),     # people/<Name>/photo.jpg  = reference photos
    "skip_dirs": [                              # folder names that are never entered
        "$RECYCLE.BIN", "System Volume Information", "node_modules", ".git",
        "__pycache__", "site-packages", "AppData", "Windows", "Program Files",
        "Program Files (x86)", ".thumbnails", "thumbnails", "cache",
    ],
    # --- matching -----------------------------------------------------------
    "match_threshold": 0.40,       # cosine similarity needed to call a face "this person"
    "top_k": 3,                    # score = mean of the best k reference similarities
    "ambiguity_margin": 0.05,      # below this lead over the 2nd best person => "check"
    "min_face_px": 40,             # ignore faces smaller than this (in the processed image)
    "min_det_score": 0.60,         # ignore low-confidence detections
    # --- automatic person discovery -----------------------------------------
    "auto_discover": True,
    "cluster_threshold": 0.45,     # similarity to join a cluster (stricter => fewer wrong merges)
    "merge_threshold": 0.60,       # clusters whose centres are this close are merged
    "min_cluster_size": 3,         # a discovered person needs at least this many faces
    "cluster_min_face_px": 60,     # only decent-size faces are used to discover people
    # --- detector / performance ---------------------------------------------
    "model_name": "buffalo_l",     # buffalo_l (best) | buffalo_s | buffalo_sc (faster)
    "model_root": "~/.insightface",
    "det_size": 800,               # detector input size; 1024+ finds smaller faces, slower
    "max_image_side": 2000,        # photos are downscaled to this before processing
    "min_image_side": 150,         # smaller images (icons, thumbnails) are skipped
    "min_file_kb": 15,             # smaller files are skipped
    "workers": 4,                  # threads used for decoding photos
    "use_gpu": "auto",             # auto | yes | no  (needs onnxruntime-gpu for yes)
}


def ensure_dirs():
    for d in (DATA_DIR, THUMB_DIR, FACE_DIR):
        d.mkdir(parents=True, exist_ok=True)


def load_settings():
    s = dict(DEFAULTS)
    if SETTINGS_FILE.exists():
        try:
            s.update(json.loads(SETTINGS_FILE.read_text("utf-8")))
        except Exception:
            pass
    return s


def save_settings(s):
    ensure_dirs()
    SETTINGS_FILE.write_text(json.dumps(s, indent=2, ensure_ascii=False), "utf-8")


def exts():
    return IMAGE_EXTS
