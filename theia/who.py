"""Who touched the ball, and their shirt number (pretrained YOLO11 person detector, PARSeq text reader).

People are followed through each rally; the number is read on every large, unoccluded view of the toucher and
voted per track, so a back that is readable between touches names the touch. Only the camera-side team is
attributed. A touch's number is "manual", "confirmed" or "unknown"; every consumer reads them through
trusted_reads(), and only manual and confirmed numbers count for a player.
"""
from __future__ import annotations

import ast
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from . import fixes
from .actions import read_touches_csv
from .jersey import JerseyReader, torso
from .paths import models_root

SKIP = {"no-touch", ""}
HYPE_ACTIONS = {"attack", "block", "dig", "serve"}

# All provisional: #1 has no held-out tracker or number-crop results yet; only detector size/conf come from them.
IMGSZ, DET_CONF = 1280, 0.2
STRIDE = 3  # detect every n-th frame (10 per second at 30 fps)
MIN_IOU, MAX_GAP = 0.3, 2  # tracker: overlap to continue a track, detection steps a person may be missed
MIN_READ_H = 0.1  # box height / frame height below which digits are not read
MAX_COVERED = 0.2  # share of the chest window another, nearer person may cover
MIN_VOTES, MIN_SHARE = 4, 0.8  # reads of the winning number on a track, and its share of the track's reads
MAX_ABOVE = 0.25  # ball above the box top, in box heights
UPPER_BODY = {"serve", "set", "attack", "block"}  # the ball cannot be below mid-body at these
# Measured on one set: 14 of 19 confirmed touches right (74%) at first; 13 of 14 (93%) with the rules above, which were
# fitted to that same sample.
# Below the 95% asked for, so automatic reads are only suggestions and hand-set numbers are all that count.
AUTO_COUNTS = False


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


def in_reach(box, ball, tol: float = 0.25) -> bool:
    """The ball is at this person's box: inside it, up to half a body above the head, or within `tol` body heights."""
    x1, y1, x2, y2 = box
    bx, by = ball
    h = y2 - y1
    return bool(np.hypot(max(x1 - bx, bx - x2, 0), max(y1 - 0.5 * h - by, by - y2, 0)) <= tol * h)


def sole_reach(boxes: np.ndarray, ball: tuple[float, float], action: str | None = None) -> int | None:
    """Index of the only person who can reach the ball; None when nobody or more than one can, or when that one
    could not have made this touch (ball beside the body, far above the head, or too low for the action)."""
    hits = [i for i, b in enumerate(boxes) if in_reach(b, ball)]
    if len(hits) != 1:
        return None
    x1, y1, x2, y2 = boxes[hits[0]]
    h, (bx, by) = y2 - y1, ball
    low = action in UPPER_BODY and by > y1 + 0.5 * h
    return hits[0] if x1 <= bx <= x2 and y1 - by <= MAX_ABOVE * h and not low else None


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    iw = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return iw * ih / np.maximum(area(a)[:, None] + area(b)[None] - iw * ih, 1e-9)


class Tracker:
    """Box-overlap tracker that gives up rather than guess: a track continues only if it and the box are each
    other's best match and no other pairing comes close. Crossing players therefore start new tracks."""

    def __init__(self):
        self.live: dict[int, tuple[np.ndarray, int]] = {}  # id -> (box, steps since seen)
        self.next = 0

    def update(self, boxes: np.ndarray) -> list[int]:
        ids, keys = [None] * len(boxes), list(self.live)
        if keys and len(boxes):
            m = iou(np.array([self.live[k][0] for k in keys]), boxes)
            for j in range(len(boxes)):
                i = int(m[:, j].argmax())
                rivals = max(np.delete(m[:, j], i).max(initial=0), np.delete(m[i], j).max(initial=0))
                if m[i, j] >= MIN_IOU and m[i].argmax() == j and rivals < 0.5 * m[i, j]:
                    ids[j] = keys[i]
        for k in keys:
            box, gap = self.live[k]
            if k not in ids:
                if gap >= MAX_GAP or (len(boxes) and iou(box[None], boxes).max() >= MIN_IOU):  # ambiguous: drop
                    del self.live[k]
                else:
                    self.live[k] = (box, gap + 1)
        for j, b in enumerate(boxes):
            if ids[j] is None:
                ids[j], self.next = self.next, self.next + 1
            self.live[ids[j]] = (b, 0)
        return ids


def covered(boxes: np.ndarray, i: int) -> float:
    """Share of person i's chest window hidden by someone nearer the camera (feet lower in the picture)."""
    x1, y1, x2, y2 = boxes[i]
    w, h = x2 - x1, y2 - y1
    win = (x1 + 0.22 * w, y1 + 0.17 * h, x2 - 0.22 * w, y1 + 0.45 * h)
    area = max((win[2] - win[0]) * (win[3] - win[1]), 1e-9)
    worst = 0.0
    for j, b in enumerate(boxes):
        if j != i and b[3] > y2:
            worst = max(worst, max(0, min(win[2], b[2]) - max(win[0], b[0])) * max(0, min(win[3], b[3]) - max(win[1], b[1])) / area)
    return worst


def decide(reads: list[tuple[int, float]], roster=()) -> dict:
    """The number of one track from its (number, confidence) reads. The roster, where there is one, says which
    numbers exist; how unusual a number looks is never a reason to reject it."""
    valid = [(n, c) for n, c in reads if not roster or n in roster]
    if valid:
        n, k = Counter(n for n, _ in valid).most_common(1)[0]
        share = k / len(valid)
        if k >= MIN_VOTES and share >= MIN_SHARE:
            return dict(number=n, conf=float(np.mean([c for m, c in valid if m == n])), votes=k, share=share, state="confirmed")
    return dict(number=None, conf=0.0, votes=0, share=0.0, state="unknown")


def windows(rallies: pd.DataFrame, frames: list[int], fps: float) -> list[tuple[int, int]]:
    """Frame ranges to detect in: the rallies, plus a little around touches outside them."""
    spans = [(int((r.start_s - 1) * fps), int((r.end_s + 1) * fps)) for r in rallies.itertuples()]
    spans += [(int(f - fps), int(f + fps)) for f in frames if not any(a <= f <= b for a, b in spans)]
    out: list[list[int]] = []
    for a, b in sorted(spans):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([max(0, a), b])
    return [(a, b) for a, b in out]


def near_touches(touches: pd.DataFrame, team: str = "A") -> pd.DataFrame:
    return touches[(touches.decoded_team == team) & ~touches.action.fillna("").isin(SKIP)]


def read_touches(video: str, touches: pd.DataFrame, rallies: pd.DataFrame, fps: float, roster=(), team: str = "A",
                 limit: int | None = None, log=print) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(one row per near-team touch, every person box at each touch, every read of a toucher's track)."""
    from ultralytics import YOLO

    det = YOLO(str(models_root() / "yolo11s.pt"))
    reader = JerseyReader()
    cap = cv2.VideoCapture(video)
    t = near_touches(touches, team).head(limit)
    spans = windows(rallies.iloc[:0] if limit else rallies, [int(f) for f in t.frame], fps)
    rows, at_touch, all_reads = [], [], []
    for w, (a, b) in enumerate(spans):
        here = t[(t.frame >= a) & (t.frame <= b)]
        if here.empty:
            continue
        wanted = sorted(set(range(a, b + 1, STRIDE)) | {int(f) for f in here.frame})
        tracker, seen, crops = Tracker(), {}, {}
        cap.set(cv2.CAP_PROP_POS_FRAMES, wanted[0])
        pos = wanted[0]
        for f in wanted:
            while pos < f:
                cap.grab()
                pos += 1
            ok, frame = cap.read()
            pos += 1
            if not ok:
                break
            res = det.predict(frame, imgsz=IMGSZ, classes=[0], conf=DET_CONF, verbose=False)[0].boxes
            boxes = res.xyxy.cpu().numpy().reshape(-1, 4)
            ids = tracker.update(boxes)
            seen[f] = (boxes, ids, res.conf.cpu().numpy())
            for i, k in enumerate(ids):
                if boxes[i, 3] - boxes[i, 1] >= MIN_READ_H * frame.shape[0] and covered(boxes, i) <= MAX_COVERED:
                    crops.setdefault(k, []).append((f, torso(frame, boxes[i]).copy()))
        votes: dict[int, list] = {}
        for r in here.itertuples():
            f, ball = int(r.frame), ast.literal_eval(r.image_xy) if isinstance(r.image_xy, str) else None
            boxes, ids, conf = seen.get(f, (np.empty((0, 4)), [], []))
            at_touch += [dict(frame=f, x1=x[0], y1=x[1], x2=x[2], y2=x[3], conf=c) for x, c in zip(boxes, conf)]
            i = sole_reach(boxes, ball, r.action) if ball else None
            row = dict(frame=f, time_s=f / fps, action=r.action, x1=np.nan, y1=np.nan, x2=np.nan, y2=np.nan)
            if i is not None:
                k = ids[i]
                row.update(x1=boxes[i, 0], y1=boxes[i, 1], x2=boxes[i, 2], y2=boxes[i, 3])
                if k not in votes:
                    votes[k] = []
                    for cf, crop in crops.get(k, []):
                        if 0 < crop.shape[0] < 64:  # small players: upscale so the recogniser sees digit strokes
                            crop = cv2.resize(crop, None, fx=64 / crop.shape[0], fy=64 / crop.shape[0], interpolation=cv2.INTER_CUBIC)
                        for n, c in reader.read_crop(crop):
                            votes[k].append((n, c))
                            bx = seen[cf][0][seen[cf][1].index(k)]
                            all_reads.append(dict(window=w, track=k, frame=cf, x1=bx[0], y1=bx[1], x2=bx[2], y2=bx[3], number=n, conf=c))
                all_reads.append(dict(window=w, track=k, frame=f, x1=np.nan, y1=np.nan, x2=np.nan, y2=np.nan, number=np.nan, conf=np.nan))
                row.update(decide(votes[k], roster))
            else:
                row.update(decide([]))
            rows.append(row)
        log(f"window {w + 1}/{len(spans)}: {len(here)} touches, {sum(x['state'] == 'confirmed' for x in rows)} confirmed so far")
    cap.release()
    return (pd.DataFrame(rows, columns=["frame", "time_s", "action", "x1", "y1", "x2", "y2", "number", "conf", "votes", "share", "state"]),
            pd.DataFrame(at_touch, columns=["frame", "x1", "y1", "x2", "y2", "conf"]),
            pd.DataFrame(all_reads, columns=["window", "track", "frame", "x1", "y1", "x2", "y2", "number", "conf"]))


def trusted_reads(out_dir: Path, sid: str, team: str = "A") -> pd.DataFrame:
    """The one way stats, highlights, reels and the overlay learn who touched: a row per near-team touch with
    `number` (None unless manual or confirmed, see AUTO_COUNTS), `state`, and `guess`, the track vote for the rally
    editor to suggest. CSVs from before the track vote have no state: unknown."""
    cols = ["frame", "time_s", "action", "number", "state", "guess"]
    tp, pf = out_dir / f"{sid}_ball_touches.csv", out_dir / f"{sid}_ball_players.csv"
    P = pd.read_csv(pf) if pf.exists() else pd.DataFrame()
    read = {int(r.frame): int(r.number) for r in P[P.state == "confirmed"].itertuples()} if "state" in P else {}
    sure = read if AUTO_COUNTS else {}
    T = near_touches(read_touches_csv(tp), team) if tp.exists() else pd.DataFrame(columns=["frame", "time_s", "action"])
    rows = [dict(frame=int(r.frame), time_s=r.time_s, action=r.action, number=sure.get(int(r.frame)),
                 state="confirmed" if int(r.frame) in sure else "unknown", guess=read.get(int(r.frame))) for r in T.itertuples()]
    for f, m in fixes.numbers(sid).items():
        near = min((r for r in rows if abs(r["frame"] - int(f)) <= 3), key=lambda r: abs(r["frame"] - int(f)), default=None)
        if near is None:  # a touch added by hand
            near = dict(frame=int(f), time_s=m["time_s"], action=m["action"])
            rows.append(near)
        near.update(number=m["number"], state="unknown" if m["number"] is None else "manual")
    d = pd.DataFrame(rows, columns=cols).sort_values("frame", ignore_index=True)
    d["number"], d["guess"] = d.number.astype("Int64"), d.guess.astype("Int64")
    return d


def player_touches(reads: pd.DataFrame, number: int) -> pd.DataFrame:
    """(time_s, action) of this shirt number's highlight-worthy touches in trusted_reads()."""
    mine = reads.number.eq(number).fillna(False).astype(bool)
    return reads[mine & reads.action.isin(HYPE_ACTIONS)][["time_s", "action"]]
