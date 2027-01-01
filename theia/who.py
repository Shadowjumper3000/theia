"""Who touched the ball, and their shirt number (pretrained YOLO11 person detector, PARSeq text reader).

People are followed through each rally; the number is read on every large, unoccluded view of the toucher and
voted per track, so a back that is readable between touches names the touch. Only the camera-side team is
attributed. With a court calibration only people standing on or just around the court are read (see in_play);
without one everybody is, as far as size and covering allow. A touch's number is "manual", "confirmed" or "unknown"; every consumer reads them through
trusted_reads(), and only manual and confirmed numbers count for a player.
"""
from __future__ import annotations

import ast
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from . import fixes
from .actions import read_touches_csv
from .court import LENGTH, WIDTH, Court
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
NEAR_H = 0.11  # median box height / frame height of a near-side player; far-side players are smaller
MIN_MOVE = 0.25  # how far a track must get, in box heights: the bench sits still, players do not
UPPER_BODY = {"serve", "set", "attack", "block"}  # the ball cannot be below mid-body at these
BOX = ["x1", "y1", "x2", "y2"]
COURT_SIDE, COURT_END = 2.0, 5.0  # metres beyond the sidelines and end lines where feet still count; servers go far back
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


def in_play(boxes: np.ndarray, court: Court | None) -> np.ndarray:
    """Which people stand on the court or just around it, by the middle of the box bottom (the feet), both halves.
    Without a calibration that cannot be told, so everybody passes."""
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    if court is None or not len(boxes):
        return np.ones(len(boxes), bool)
    x, y = court.to_court(np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]], axis=1)).T
    return (x >= -COURT_END) & (x <= LENGTH + COURT_END) & (y >= -COURT_SIDE) & (y <= WIDTH + COURT_SIDE)


def court_name(spec, second: float = 0.0) -> str | None:
    """A set's `court` is a calibration name or, where the camera was moved during the set, a list of
    [from_second, name] in order."""
    if isinstance(spec, list):
        return next((name for start, name in reversed(spec) if second >= start), spec[0][1])
    return spec


def courts_of(game, sid: str, fps: float) -> Callable[[int], Court] | None:
    """frame -> the court calibration in force then; None without a calibration."""
    spec = game.set_config(sid).get("court")
    parts = spec if isinstance(spec, list) else [[0, spec]]
    if not all(name and game.calib(name).exists() for _, name in parts):
        if isinstance(spec, list):  # a typo here would silently use a neighbouring position
            raise SystemExit(f"[{sid}] a calibration named in `court` is missing: {spec}")
        return None
    courts = {name: Court.load(game.calib(name)) for _, name in parts}
    return lambda frame: courts[court_name(parts, frame / fps)]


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


def _read(reader, crop: np.ndarray) -> list[tuple[int, float]]:
    if 0 < crop.shape[0] < 64:  # small players: upscale so the recogniser sees digit strokes
        crop = cv2.resize(crop, None, fx=64 / crop.shape[0], fy=64 / crop.shape[0], interpolation=cv2.INTER_CUBIC)
    return reader.read_crop(crop)


def read_touches(video: str, touches: pd.DataFrame, rallies: pd.DataFrame, fps: float, roster=(), team: str = "A",
                 limit: int | None = None, log=print, court: Court | Callable[[int], Court] | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(one row per near-team touch, every person box at each touch, every read of a toucher's track)."""
    from ultralytics import YOLO

    court_at = court if callable(court) else lambda frame: court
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
            there = in_play(boxes, court_at(f))  # spectators are still tracked and still cover players, but not read
            for i, k in enumerate(ids):
                if there[i] and boxes[i, 3] - boxes[i, 1] >= MIN_READ_H * frame.shape[0] and covered(boxes, i) <= MAX_COVERED:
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
                        for n, c in _read(reader, crop):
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


class Tagger:
    """Number tags for every near-side player of a rendered window: "this player wears this number", nothing about
    touches. Stats never see them. Person boxes and number reads are cached per source frame, so overlapping and
    repeated renders only pay for frames not seen before."""

    def __init__(self, cache: Path, roster=(), court: Court | None = None):
        self.cache, self.roster, self.court, self.models = cache, roster, court, None

    def _people(self, frame: np.ndarray) -> list[list[float]]:
        """[x1, y1, x2, y2, number, conf] of everybody in the frame; number NaN where none was read."""
        if self.models is None:
            from ultralytics import YOLO

            self.models = YOLO(str(models_root() / "yolo11s.pt")), JerseyReader()
        det, reader = self.models
        boxes = det.predict(frame, imgsz=IMGSZ, classes=[0], conf=DET_CONF, verbose=False)[0].boxes.xyxy.cpu().numpy()
        out = []
        for i, b in enumerate(boxes.reshape(-1, 4)):
            read = []
            if b[3] - b[1] >= NEAR_H * frame.shape[0] and covered(boxes, i) <= MAX_COVERED:
                read = _read(reader, torso(frame, b))
            out.append([*map(float, b), *(read[0] if read else (np.nan, np.nan))])
        return out

    def reads(self, src, first: int) -> tuple[pd.DataFrame, int, int]:
        """(cached rows of the file's frames, frame height, last frame). `src` starts at source frame `first`."""
        cols = ["frame", *BOX, "number", "conf"]
        # shortcut: keyed by frame number alone; remove the file if a set's video is replaced.
        have = pd.read_csv(self.cache) if self.cache.exists() else pd.DataFrame(columns=cols)
        done, new, f = set(have.frame), [], first
        cap = cv2.VideoCapture(str(src))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        while cap.grab():
            if f % STRIDE == 0 and f not in done:
                people = self._people(cap.retrieve()[1])
                new += [[f, *p] for p in people] or [[f] + [np.nan] * 6]  # an empty frame is done too
            f += 1
        cap.release()
        if new:
            add = pd.DataFrame(new, columns=cols)
            have = add if have.empty else pd.concat([have, add], ignore_index=True)
            tmp = self.cache.with_suffix(".tmp")
            have.to_csv(tmp, index=False)
            tmp.replace(self.cache)
        return have[have.frame.between(first, f - 1)], height, f - 1

    def __call__(self, src, first: int) -> dict[int, list[tuple[list[float], int]]]:
        """{source frame: [(box, number)]} to draw."""
        rows, height, last = self.reads(src, first)
        return tags_by_frame(tracks(rows), height, self.roster, first, last, self.court)


def tracks(rows: pd.DataFrame) -> list[pd.DataFrame]:
    """The rows of each tracked person, from the cached per-frame rows."""
    tracker, ids, parts = Tracker(), [], []
    for _, g in rows.sort_values("frame", kind="stable").groupby("frame", sort=True):
        g = g.dropna(subset=["x1"])
        parts.append(g)
        ids += tracker.update(g[BOX].to_numpy(float))
    return [t for _, t in pd.concat(parts).groupby(np.array(ids))] if ids else []


def on_court(t: pd.DataFrame, height: int, court: Court | None = None) -> bool:
    """A near-side player: large enough, not sitting still and, with a calibration, mostly on the court. Without
    one somebody large who walks along the sideline still passes. `court` may be a function of the frame."""
    if callable(court):
        court = court(int(t.frame.iloc[0]))
    h = (t.y2 - t.y1).median()
    # a median of three detections: one jumping box is not movement
    path = [((t.x1 + t.x2) / 2).rolling(3, 1).median(), t.y2.rolling(3, 1).median()]
    return bool(in_play(t[BOX].to_numpy(float), court).mean() > 0.5 and h >= NEAR_H * height and np.hypot(*(p.max() - p.min() for p in path)) >= MIN_MOVE * h)


def tags_by_frame(people: list[pd.DataFrame], height: int, roster, first: int, last: int,
                  court: Court | None = None) -> dict:
    """Vote each track; a tag lives only between two detections one step apart, so it goes when the track is lost.
    Two people with one number in a frame: neither is tagged."""
    out: dict[int, list] = {}
    for t in people:
        # every read counts against the vote, also numbers nobody wears: an arm edge read as 1 here and 7 there
        # must not turn into a clean vote for 7
        n = decide([(int(r.number), r.conf) for r in t.dropna(subset=["number"]).itertuples()])["number"]
        if n is None or (roster and n not in roster) or not on_court(t, height, court):
            continue
        f, b = t.frame.to_numpy(int), t[BOX].to_numpy(float)
        for i in range(len(f)):
            step = i + 1 < len(f) and f[i + 1] - f[i] == STRIDE
            for k in range(STRIDE if step else 1):
                box = b[i] + (b[i + 1] - b[i]) * k / STRIDE if k else b[i]
                if first <= f[i] + k <= last:
                    out.setdefault(int(f[i] + k), []).append((box.tolist(), n))
    for f, tags in out.items():
        count = Counter(n for _, n in tags)
        out[f] = [x for x in tags if count[x[1]] == 1]
    return out
