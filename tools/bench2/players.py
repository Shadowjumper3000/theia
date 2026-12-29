"""Person / sports-ball detection sweep on fixed still frames.

`run`: every setting on every still (cached, resumable). `sheets`: numbered proposals to label by eye.
`score`: recall / extra boxes against work/bench2/ref/players.json (AI-labelled).
"""
from __future__ import annotations

import json
import sys
import time

import common as C  # first: thread limits must be set before numpy loads
import numpy as np
import pandas as pd

N_STILLS = 4
SIZES = (640, 960, 1280, 1600, 1920)
EXTRA = ("1280+tile2", "1280+auto")  # second pass on tiles / on the measured small-player band
CONF_FLOOR = 0.05


def stills() -> dict[str, list[int]]:
    out = {}
    for v in C.TUNE + C.HELD:
        f = C.activity_frames(v)
        out[v] = [f[int(i)] for i in np.linspace(0.08, 0.92, N_STILLS) * (len(f) - 1)]
    return out


def predict(model, img, imgsz, offset=(0, 0)) -> np.ndarray:
    """(n, 6): x1 y1 x2 y2 conf class in full-frame pixels."""
    r = model.predict(img, imgsz=imgsz, conf=CONF_FLOOR, classes=[0, 32], verbose=False)[0].boxes
    d = np.column_stack([r.xyxy.numpy(), r.conf.numpy(), r.cls.numpy()]).reshape(-1, 6)
    d[:, :4] += np.tile(offset, 2)
    return d


def merge(*dets) -> np.ndarray:
    import supervision as sv

    d = np.concatenate(dets)
    if not len(d):
        return d
    s = sv.Detections(xyxy=d[:, :4], confidence=d[:, 4], class_id=d[:, 5].astype(int))
    m = s.with_nms(threshold=0.5, class_agnostic=False)
    return np.column_stack([m.xyxy, m.confidence, m.class_id])


def small_band(boxes: np.ndarray, W: int, H: int, small_frac: float = 0.14) -> tuple[int, int, int, int] | None:
    """Image rectangle around the players that look small (under `small_frac` of the frame height), measured
    from a first detection pass, so no calibration and no assumption about the camera position. None when
    there are too few small players or the rectangle would be most of the frame anyway."""
    h = boxes[:, 3] - boxes[:, 1]
    b = boxes[h < small_frac * H]
    if len(b) < 3:
        return None
    pad = np.median(b[:, 3] - b[:, 1])
    x0, y0 = np.percentile(b[:, 0], 5) - pad, np.percentile(b[:, 1], 5) - pad
    x1, y1 = np.percentile(b[:, 2], 95) + pad, np.percentile(b[:, 3], 95) + pad / 2
    x0, y0, x1, y1 = int(max(0, x0)), int(max(0, y0)), int(min(W, x1)), int(min(H, y1))
    if (x1 - x0) * (y1 - y0) > 0.6 * W * H:
        return None
    return x0, y0, x1, y1


def detect(model, img, setting: str) -> np.ndarray:
    H, W = img.shape[:2]
    if "+" not in setting:
        return predict(model, img, int(setting))
    base, kind = setting.split("+")
    d = predict(model, img, int(base))
    if kind == "tile2":  # two overlapping halves, each at the base size
        parts = [predict(model, img[:, x:x + W * 11 // 20], int(base), (x, 0)) for x in (0, W - W * 11 // 20)]
        return merge(d, *parts)
    band = small_band(d[(d[:, 5] == 0) & (d[:, 4] >= 0.3), :4], W, H)
    if band is None:
        return d
    x0, y0, x1, y1 = band
    size = int(min(1920, np.ceil(max(x1 - x0, y1 - y0) * 2 / 32) * 32))
    return merge(d, predict(model, img[y0:y1, x0:x1], size, (x0, y0)))


def run() -> None:
    import torch
    from ultralytics import YOLO

    import cv2

    torch.set_num_threads(C.THREADS)
    cv2.setNumThreads(1)
    model = YOLO(C.YOLO)
    out = C.OUT / "stills"
    out.mkdir(parents=True, exist_ok=True)
    settings = [str(s) for s in SIZES] + list(EXTRA)
    for v, frames in stills().items():
        todo = [s for s in settings if not (out / f"{v}_{s}.json").exists()]
        if not todo:
            continue
        imgs = list(C.read_frames(v, frames))
        for s in todo:
            t = time.time()
            res = {str(f): detect(model, img, s).round(2).tolist() for f, img in imgs}
            (out / f"{v}_{s}.json").write_text(json.dumps({"secs_per_frame": (time.time() - t) / len(imgs), "frames": res}))
            print(v, s, round((time.time() - t) / len(imgs), 2), "s/frame", flush=True)


def load(v: str, s: str) -> dict:
    return json.loads((C.OUT / "stills" / f"{v}_{s}.json").read_text())


def proposals(v: str, f: int) -> np.ndarray:
    """Union of the high-recall settings; the labeller picks the on-court players among these."""
    d = merge(*[np.array(load(v, s)["frames"][str(f)]).reshape(-1, 6) for s in ("1280", "1920", "1280+tile2")])
    d = d[(d[:, 5] == 0) & (d[:, 4] >= 0.15)]
    return d[np.argsort(d[:, 0])]


def sheets() -> None:
    import cv2

    out = C.OUT / "label"
    out.mkdir(parents=True, exist_ok=True)
    for v, frames in stills().items():
        for f, img in C.read_frames(v, frames):
            for i, b in enumerate(proposals(v, f)):
                x1, y1, x2, y2 = b[:4].astype(int)
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 255), 1)
                cv2.putText(img, str(i), (x1, max(12, y1 - 2 - 14 * (i % 2))), 0, 0.55, (0, 0, 0), 3)
                cv2.putText(img, str(i), (x1, max(12, y1 - 2 - 14 * (i % 2))), 0, 0.55, (0, 255, 255), 1)
            # the lower-middle of the frame holds the whole court in all three camera positions
            cv2.imwrite(str(out / f"{v}_{f}.jpg"), img[150:1080])


def reference() -> dict:
    """{(video, frame): (n, 4) boxes} of the on-court players, ref/players.json."""
    ref = json.loads((C.REF / "players.json").read_text())
    ref.pop("_note", None)
    return {(v, f): np.array(b, float).reshape(-1, 4) for v, frames in ref.items() for f, b in frames.items()}


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    i = np.prod(np.clip(rb - lt, 0, None), axis=2)
    area = lambda x: np.prod(x[:, 2:] - x[:, :2], axis=1)
    return i / (area(a)[:, None] + area(b)[None] - i + 1e-9)


def matched(ref: np.ndarray, det: np.ndarray, thr: float = 0.4) -> np.ndarray:
    """One-to-one greedy match; True per reference box that has a detection."""
    hit = np.zeros(len(ref), bool)
    if not len(ref) or not len(det):
        return hit
    m = iou(ref, det)
    while m.max() >= thr:
        i, j = np.unravel_index(m.argmax(), m.shape)
        hit[i] = True
        m[i, :] = -1
        m[:, j] = -1
    return hit


HEIGHTS = ((0, 90, "<90px"), (90, 150, "90-150px"), (150, 10000, ">150px"))


def score() -> pd.DataFrame:
    ref = reference()
    rows = []
    for s in [str(x) for x in SIZES] + list(EXTRA):
        cache = {v: load(v, s) for v in {k[0] for k in ref}}
        for conf in (0.1, 0.2, 0.3, 0.4, 0.5):
            for (v, f), boxes in ref.items():
                d = np.array(cache[v]["frames"][f]).reshape(-1, 6)
                d = d[(d[:, 5] == 0) & (d[:, 4] >= conf), :4]
                hit = matched(boxes, d)
                for b, h in zip(boxes, hit):
                    px = b[3] - b[1]
                    rows.append(dict(setting=s, conf=conf, video=v, split=C.split_of(v), view=C.VIEW[v], hit=h,
                                     height=next(n for lo, hi, n in HEIGHTS if lo <= px < hi), boxes=len(d),
                                     n_ref=len(boxes), secs=cache[v]["secs_per_frame"]))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    C.prepare()
    {"run": run, "sheets": sheets}[sys.argv[1]]()
