"""Ball detection with VballNet (github.com/asigatchov/vball-net): a TrackNet-style heatmap
network that looks at 3 consecutive frames, so motion blur helps instead of hurting.

Runs as its own stage over rally-ish time (every frame the detection stage processed,
plus the frames in between) and writes ball candidates that the ball tracker merges with
the YOLO ones. Zero-shot on the first test video it found the ball in about 2.5x as many
rally frames as COCO 'sports ball', agreeing with YOLO where both saw it.
"""
from __future__ import annotations

import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .paths import models_root

IN_W, IN_H = 512, 288
DEFAULT_MODEL = "vballnet/vb-models/VballNetV1_150_h288_w512.onnx"


def _peak(heat: np.ndarray, threshold: float, frame_w: int, frame_h: int):
    """Largest blob above threshold -> (x, y, w, h, peak) in frame pixels, or None."""
    _, binary = cv2.threshold(heat, threshold, 1.0, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours((binary * 255).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    m = cv2.moments(c)
    if m["m00"] == 0:
        return None
    x, y, w, h = cv2.boundingRect(c)
    sx, sy = frame_w / IN_W, frame_h / IN_H
    return m["m10"] / m["m00"] * sx, m["m01"] / m["m00"] * sy, w * sx, h * sy, float(heat.max())


def detect_ball(video: str | Path, out_csv: Path, start: int, end: int, frames: set[int] | None = None,
                model: str = DEFAULT_MODEL, threshold: float = 0.5, threads: int | None = None) -> Path:
    """Ball candidates for [start, end). `frames` limits work to frames of interest (e.g. play);
    the two frames before each are decoded too because the network needs 3 in a row."""
    import onnxruntime as ort

    path = Path(model) if Path(model).is_absolute() else models_root() / model
    opts = ort.SessionOptions()
    if threads:
        opts.intra_op_num_threads = threads  # leave cores free so the laptop stays usable
    sess = ort.InferenceSession(str(path), opts)
    name = sess.get_inputs()[0].name
    cap = cv2.VideoCapture(str(video))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    buf: deque = deque(maxlen=3)
    rows = []
    t0 = time.time()
    for f in range(start, end):
        want = frames is None or f in frames or (f + 1) in frames or (f + 2) in frames
        if not want:
            ok = cap.grab()  # decode-free skip keeps the stream position
            buf.clear()
            if not ok:
                break
            continue
        ok, frame = cap.read()
        if not ok:
            break
        small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), (IN_W, IN_H)).astype(np.float32) / 255
        buf.append(small)
        if frames is not None and f not in frames:
            continue
        while len(buf) < 3:
            buf.appendleft(small)
        x = np.concatenate(list(buf), axis=2)[None].transpose(0, 3, 1, 2)
        heat = sess.run(None, {name: x})[0][0, 2]
        hit = _peak(heat, threshold, W, H)
        if hit is not None:
            rows.append((f, *hit))
        if (f - start) % 1000 == 0 and f > start:
            print(f"  vballnet frame {f}/{end}  {(f - start) / (time.time() - t0):.1f} fps", flush=True)
    cap.release()
    pd.DataFrame(rows, columns=["frame", "x", "y", "w", "h", "conf"]).to_csv(out_csv, index=False)
    print(f"vballnet: ball in {len(rows)} frames")
    return out_csv
