"""
config.py — Central configuration for Edge AI Video Analysis.

All tuneable values live here. Import this module anywhere in the project
instead of scattering magic numbers across files.

Run directly to verify your environment:
    python config.py
"""

import sys
import os
from pathlib import Path

# ─── Paths ─────────────────────────────────────────────────────────────────────

ROOT_DIR   = Path(__file__).parent.resolve()
DATA_DIR   = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"

# SQLite database file
DB_PATH = DATA_DIR / "detections.db"

# YOLOv8n weights — downloaded automatically by ultralytics on first use
MODEL_NAME = "yolov8n.pt"
MODEL_PATH = MODELS_DIR / MODEL_NAME

# ─── Video Capture ─────────────────────────────────────────────────────────────

WEBCAM_INDEX      = 0          # 0 = default built-in webcam
CAPTURE_WIDTH     = 640        # pixels — lightweight for 8 GB RAM
CAPTURE_HEIGHT    = 480        # pixels
CAPTURE_FPS       = 30         # target frames per second

# ─── Detection ─────────────────────────────────────────────────────────────────

CONFIDENCE_THRESHOLD = 0.40    # discard detections below this score (0–1)
IOU_THRESHOLD        = 0.45    # non-max suppression overlap threshold
MAX_DETECTIONS       = 50      # cap per frame to limit memory use
DEVICE               = "auto"  # "auto" → GPU if available, else CPU

# ─── Tracking ──────────────────────────────────────────────────────────────────

TRACK_BUFFER         = 30      # frames to keep a lost track alive
MIN_BOX_AREA         = 100     # pixels² — ignore tiny detections

# ─── Optimisation ──────────────────────────────────────────────────────────────

# Frame-skip: process every Nth frame (1 = no skip, 2 = process every 2nd, …)
FRAME_SKIP_BASELINE  = 1
FRAME_SKIP_OPTIMISED = 2

# Resolution scale applied before inference (1.0 = full, 0.5 = half)
SCALE_BASELINE       = 1.0
SCALE_OPTIMISED      = 0.75

# ─── Dashboard ─────────────────────────────────────────────────────────────────

DASHBOARD_TITLE      = "Edge AI — Real-Time Video Analysis"
CHART_HISTORY_FRAMES = 100     # rolling window for time-series charts
MAX_DB_ROWS_DISPLAY  = 500     # rows shown in the history table

# ─── Classes of interest (empty list = detect all COCO classes) ────────────────

CLASSES_OF_INTEREST: list[int] = []   # e.g. [0, 2, 7] for person, car, truck


# ══════════════════════════════════════════════════════════════════════════════
# Environment verification — runs when you execute:  python config.py
# ══════════════════════════════════════════════════════════════════════════════

def verify_environment() -> None:
    print("=" * 60)
    print("  Edge AI Video Analysis — Environment Check")
    print("=" * 60)

    # Python version
    py = sys.version_info
    print(f"\n  Python      : {py.major}.{py.minor}.{py.micro}", end="  ")
    print("✓" if py >= (3, 9) else "✗  (need 3.9+)")

    # PyTorch + CUDA
    try:
        import torch
        print(f"  PyTorch     : {torch.__version__}  ✓")

        cuda_available = torch.cuda.is_available()
        if cuda_available:
            gpu_name  = torch.cuda.get_device_name(0)
            vram_gb   = torch.cuda.get_device_properties(0).total_memory / 1e9
            print(f"  CUDA        : available  ✓")
            print(f"  GPU         : {gpu_name}")
            print(f"  VRAM        : {vram_gb:.1f} GB")
        else:
            print("  CUDA        : NOT available — will use CPU")
    except ImportError:
        print("  PyTorch     : NOT installed  ✗")

    # OpenCV
    try:
        import cv2
        print(f"  OpenCV      : {cv2.__version__}  ✓")
    except ImportError:
        print("  OpenCV      : NOT installed  ✗")

    # Ultralytics (YOLOv8)
    try:
        import ultralytics
        print(f"  Ultralytics : {ultralytics.__version__}  ✓")
    except ImportError:
        print("  Ultralytics : NOT installed  ✗")

    # Streamlit
    try:
        import streamlit
        print(f"  Streamlit   : {streamlit.__version__}  ✓")
    except ImportError:
        print("  Streamlit   : NOT installed  ✗")

    # psutil
    try:
        import psutil
        ram_gb = psutil.virtual_memory().total / 1e9
        print(f"  psutil      : {psutil.__version__}  ✓")
        print(f"  Total RAM   : {ram_gb:.1f} GB")
    except ImportError:
        print("  psutil      : NOT installed  ✗")

    # GPUtil
    try:
        import GPUtil
        gpus = GPUtil.getGPUs()
        if gpus:
            print(f"  GPUtil      : ✓  ({len(gpus)} GPU detected)")
        else:
            print("  GPUtil      : ✓  (no GPU detected via GPUtil)")
    except ImportError:
        print("  GPUtil      : NOT installed  ✗")

    # Directories
    print(f"\n  Project root: {ROOT_DIR}")
    for d in [DATA_DIR, MODELS_DIR]:
        d.mkdir(parents=True, exist_ok=True)
        print(f"  {d.name:12}: {d}  ✓")

    print("\n" + "=" * 60)
    print("  Config check complete.")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    verify_environment()
