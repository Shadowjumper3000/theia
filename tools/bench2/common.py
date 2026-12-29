"""Shared setup of the multi-view benchmark: fixed sample, paths, offline guards.

Footage, labels and weights are read from THEIA_SRC (read-only, default this checkout); everything written goes to
work/bench2. Videos named after a club go by a neutral alias; work/bench2/videos.json (not committed) maps
alias -> file stem, e.g. {"match_a_set1": "<stem of the upload>"}.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = Path(os.environ.get("THEIA_SRC", ROOT))
OUT = ROOT / "work" / "bench2"
REF = Path(__file__).parent / "ref"  # AI-labelled reference, no frames or names
THREADS = 4
os.environ.update(YOLO_OFFLINE="true", OMP_NUM_THREADS=str(THREADS), THEIA_HOME=str(OUT / "home"))
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
# shared machine: hard cap at THREADS cores whatever thread pools the libraries start
os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[-THREADS:])

YOLO = str(SRC / "models" / "yolo11s.pt")
BALL_MODELS = {
    "V1-3f (current)": SRC / "models/vballnet/vb-models/VballNetV1_150_h288_w512.onnx",
    "FastV1-3f": SRC / "models/vballnet/vb-models/VballNetFastV1_155_h288_w512.onnx",
    "V4c-9f": SRC / "work/web/bench/models/VballNetV4c_seq9_grayscale_20260908_213829.onnx",
    "GridV2b-9f": SRC / "work/web/bench/models/VballNetGridV2b_seq9_grayscale_20260909_001145.onnx",
    "GridV3-9f": SRC / "work/web/bench/models/VballNetGridV3_seq9_grayscale_20260908_225156.onnx",
    "RAVEL-9f": SRC / "work/web/bench/models/RAVEL-VB-013-9f.onnx",
}

# split by VIDEO, fixed before any tuning; each half has an endline and a raised end view. "raised end" is behind the
# end line, off centre and higher than "corner". No video here is side-on: that camera is untested.
VIEW = {"game_1": "endline", "game_2": "endline", "game_3": "endline", "game_4": "endline", "match_a_set1": "endline",
        "match_b_set1": "raised end", "match_b_set4": "raised end", "training_4": "corner", "training_5": "corner"}
TUNE = ["game_1", "match_b_set1", "training_4"]
HELD = ["game_3", "match_a_set1", "match_b_set4", "training_5"]
BALL_ONLY = {"tune": ["game_2"], "held": ["game_4"]}  # extra hand touch labels


def split_of(v: str) -> str:
    return "tune" if v in TUNE or v in BALL_ONLY["tune"] else "held"


def stem(v: str) -> str:
    """The file stem behind a video id."""
    names = OUT / "videos.json"
    return json.loads(names.read_text()).get(v, v) if names.exists() else v


def video(v: str) -> str:
    sub = "training" if v.startswith("training") else "game"
    return str(SRC / "data" / "uploads" / sub / f"{stem(v)}.mp4")


def prepare() -> None:
    """Private copy of the torch cache so loading PARSeq / MobileNet never writes into THEIA_SRC."""
    dst = OUT / "home" / "models" / "torch"
    if not dst.exists():
        shutil.copytree(SRC / "models" / "torch", dst, ignore=shutil.ignore_patterns("__pycache__"))
    if not Path(YOLO).exists():
        raise FileNotFoundError(f"{YOLO}: refusing to run, Ultralytics would download it")


def activity_frames(v: str) -> list[int]:
    """Frames where play is known to happen: hand-labelled touches, else ball candidates."""
    import pandas as pd

    h = SRC / "input" / "web" / f"{stem(v)}_touch_labels.csv"
    if h.exists():
        d = pd.read_csv(h)
        d = d[~d.label.isin(["no-touch", "point", "ignore"])]
    elif (SRC / "work" / "web" / stem(v) / "candidates.csv").exists():
        d = pd.read_csv(SRC / "work" / "web" / stem(v) / "candidates.csv")
    else:  # never processed: spread evenly over the video (30 fps)
        import cv2

        n = int(cv2.VideoCapture(video(v)).get(cv2.CAP_PROP_FRAME_COUNT))
        return [int(i) for i in range(n // 20, n * 19 // 20, 900)]
    return sorted(int(f) for f in d.frame.unique())


def read_frames(v: str, frames):
    """Yields (frame index, image) for sorted frame indices."""
    import cv2

    cap = cv2.VideoCapture(video(v))
    at = -10**9
    for f in frames:
        if not 0 <= f - at < 200:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            at = f
        while at < f:
            cap.grab()
            at += 1
        ok, img = cap.read()
        at += 1
        if ok:
            yield f, img
    cap.release()
