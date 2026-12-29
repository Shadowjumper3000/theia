"""Who touched the ball: nearest person to the ball at each touch (pretrained YOLO11 person
detector) and their shirt number (pretrained PARSeq text reader, see jersey.py).

Only the camera-side team is attributed: its backs face the camera, the far team's numbers
are a few pixels tall. One frame per touch, so cost scales with touches, not video length.
"""
from __future__ import annotations

import ast
from collections import Counter

import cv2
import numpy as np
import pandas as pd

from .jersey import JerseyReader, torso
from .paths import models_root

SKIP = {"no-touch", ""}
OFFSETS = (0, -12, -6, 6, 12)  # touch frame first: it picks the person


def nearest_person(boxes: np.ndarray, ball: tuple[float, float]) -> int | None:
    """Index of the box closest to the ball (0 inside it); the ball counts as 'near' above the head too."""
    if not len(boxes):
        return None
    bx, by = ball
    dx = np.maximum(np.maximum(boxes[:, 0] - bx, bx - boxes[:, 2]), 0)
    dy = np.maximum(np.maximum(boxes[:, 1] - 0.5 * (boxes[:, 3] - boxes[:, 1]) - by, by - boxes[:, 3]), 0)
    d = np.hypot(dx, dy)
    i = int(d.argmin())
    return i if d[i] < 0.6 * (boxes[i, 3] - boxes[i, 1]) else None


def read_touches(video: str, touches: pd.DataFrame, fps: float, team: str = "A",
                 limit: int | None = None) -> pd.DataFrame:
    from ultralytics import YOLO

    det = YOLO(str(models_root() / "yolo11s.pt"))
    reader = JerseyReader()
    cap = cv2.VideoCapture(video)
    t = touches[(touches.decoded_team == team) & ~touches.action.fillna("").isin(SKIP)]
    rows = []
    for _, r in t.head(limit).iterrows():
        if pd.isna(r.image_xy):
            continue
        ball = ast.literal_eval(r.image_xy)
        box, at_touch, best = None, None, (None, 0.0)
        for off in OFFSETS:  # the same person over +-0.4 s: size and angle change, so one view may be readable
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(r.frame) + off))
            ok, frame = cap.read()
            if not ok:
                continue
            boxes = det.predict(frame, imgsz=1280, classes=[0], conf=0.3, verbose=False)[0].boxes.xyxy.cpu().numpy()
            if box is None:
                i = nearest_person(boxes, ball)
            else:  # follow the person found at the touch frame
                c = boxes[:, [0, 2]].mean(1), boxes[:, [1, 3]].mean(1)
                d = np.hypot(c[0] - (box[0] + box[2]) / 2, c[1] - (box[1] + box[3]) / 2) if len(boxes) else []
                i = int(np.argmin(d)) if len(boxes) and d.min() < 0.8 * (box[3] - box[1]) else None
            if i is None:
                continue
            box = boxes[i]
            crop = torso(frame, box)
            if 0 < crop.shape[0] < 64:  # small players: upscale so the recogniser sees digit strokes
                crop = cv2.resize(crop, None, fx=64 / crop.shape[0], fy=64 / crop.shape[0], interpolation=cv2.INTER_CUBIC)
            reads = reader.read_crop(crop)
            if reads and reads[0][1] > best[1]:
                best = reads[0]
            if at_touch is None:
                at_touch = box
        if box is None:
            continue
        rows.append(dict(frame=int(r.frame), time_s=r.frame / fps, action=r.action, x1=at_touch[0], y1=at_touch[1],
                         x2=at_touch[2], y2=at_touch[3], number=best[0], conf=best[1]))
    cap.release()
    return pd.DataFrame(rows, columns=["frame", "time_s", "action", "x1", "y1", "x2", "y2", "number", "conf"])


def vote(reads: pd.DataFrame, min_reads: int = 2) -> dict[int, float]:
    """Numbers seen at least min_reads times across the match -> total confidence (drops one-off OCR noise)."""
    c = Counter(reads.number.dropna().astype(int))
    return {n: float(reads[reads.number == n].conf.sum()) for n, k in c.items() if k >= min_reads}


HYPE_ACTIONS = {"attack", "block", "dig", "serve"}
MIN_CONF = 0.3


def accepted_numbers(parts: dict[str, pd.DataFrame], roster=()) -> dict[str, dict[int, int]]:
    """{set: {touch frame: shirt number}} of the reads worth showing: the number was seen at least twice in the
    match, this read is confident, and the number is on the scoresheet roster if there is one."""
    if not parts:
        return {}
    keep = set(vote(pd.concat(parts.values())))
    if roster:
        keep &= set(roster)
    return {sid: {int(r.frame): int(r.number) for r in p.itertuples() if r.number in keep and r.conf >= MIN_CONF}
            for sid, p in parts.items()}


def in_reach(box, ball, tol: float = 0.25) -> bool:
    """The ball is at this person's box: inside it, up to half a body above the head, or within `tol` body heights."""
    x1, y1, x2, y2 = box
    bx, by = ball
    h = y2 - y1
    return bool(np.hypot(max(x1 - bx, bx - x2, 0), max(y1 - 0.5 * h - by, by - y2, 0)) <= tol * h)


def player_touches(P: pd.DataFrame, T: pd.DataFrame, number: int, min_conf: float = MIN_CONF, tol: float = 0.25) -> pd.DataFrame:
    """(time_s, action) of touches that really are this shirt number's: the number was read confidently and the ball is
    at the person's box at the touch (inside it, up to half a body above the head, or within `tol` body heights).
    Looser matching in read_touches picks the nearest person, who may only be standing close to the ball."""
    d = P[(P.number == number) & (P.conf >= min_conf) & P.action.isin(HYPE_ACTIONS)].merge(T[["frame", "image_xy"]], on="frame")
    keep = []
    for r in d.itertuples():
        if in_reach((r.x1, r.y1, r.x2, r.y2), ast.literal_eval(r.image_xy), tol):
            keep.append((r.time_s, r.action))
    return pd.DataFrame(keep, columns=["time_s", "action"])
