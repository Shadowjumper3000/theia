"""Two follow-up measurements.

`persons`: person boxes on the judged ball frames and the hand-labelled touch frames, for the false-ball
analysis (score_zones). `follow`: the player of saved touches followed over +-2 s, every view read by PARSeq;
`followsheets` shows them for labelling (ref/follow.json); score_follow() compares ways of choosing frames.
"""
from __future__ import annotations

import json
import sys

import common as C  # first: thread limits must be set before numpy loads
import numpy as np
import pandas as pd

import balls as B

FOLLOW_VIDEOS = ("game_1", "game_3")
PER_VIDEO = 14
SPAN, STEP = 60, 3  # frames either side of the touch, and between views


def _model():
    import cv2
    import torch
    from ultralytics import YOLO

    torch.set_num_threads(C.THREADS)
    cv2.setNumThreads(1)
    return YOLO(C.YOLO)


def persons() -> None:
    model, rows = _model(), []
    for v in B.videos():
        frames = set(B.judged_frames(v))
        h = B.labels(v)
        if h is not None:
            frames |= {int(f) for a, b in B.clips(v) for f in h.frame[h.frame.between(a, b - 1)]}
        for f, img in C.read_frames(v, sorted(frames)):
            r = model.predict(img, imgsz=1280, conf=0.3, classes=[0], verbose=False)[0].boxes
            rows += [(v, f, *b) for b in r.xyxy.tolist()]
        print(v, len(frames), flush=True)
        pd.DataFrame(rows, columns=["video", "frame", "x1", "y1", "x2", "y2"]).to_csv(C.OUT / "persons.csv", index=False)


def zone(p: np.ndarray, boxes: np.ndarray) -> str:
    """Where on a person a ball position lies: feet, head, body, or clear of everyone."""
    out = "clear"
    for x1, y1, x2, y2 in boxes:
        w, h = x2 - x1, y2 - y1
        if not (x1 - 0.1 * w <= p[0] <= x2 + 0.1 * w and y1 - 0.05 * h <= p[1] <= y2 + 0.05 * h):
            continue
        if p[1] >= y2 - 0.15 * h:
            return "feet"
        out = "head" if p[1] <= y1 + 0.18 * h else ("body" if out == "clear" else out)
    return out


def _speed(track: pd.DataFrame, f: int, p: np.ndarray) -> float:
    """Largest px/frame between this candidate and the same model's candidates up to 6 frames away that are close
    enough to be the same object: near zero for a false hit on a resting shoe, large for a ball in play."""
    near = track[(track.frame != f) & ((track.frame - f).abs() <= 6)]
    if near.empty:
        return 0.0
    k = (near.frame - f).abs().to_numpy()
    d = np.hypot(near.x - p[0], near.y - p[1]).to_numpy()
    ok = d <= 0.08 * 1080 * k  # Settings.ball_gate
    return float(np.median(d[ok] / k[ok])) if ok.any() else 0.0


RULES = {"keep all": lambda z, v: True,
         "drop feet": lambda z, v: z != "feet",
         "drop feet if slow": lambda z, v: not (z == "feet" and v < 6),
         "drop feet+head if slow": lambda z, v: not (z in ("feet", "head") and v < 6)}


def score_zones(tag: str, mode: str, thr: float) -> pd.DataFrame:
    """Judged-frame candidates of one model by zone and truth, and what each rule keeps of them."""
    truth, unsure = B.reference()
    boxes = pd.read_csv(C.OUT / "persons.csv")
    rows = []
    for v in B.videos():
        if B.proposals(tag.split(">")[0], v, thr) is None:
            continue
        track = pd.concat([t for _, t in B.pipeline_input(tag, v, thr, mode)])
        for f in B.judged_frames(v):
            for r in track[track.frame == f].itertuples():
                p = np.array([r.x, r.y])
                if any(u[0] == v and u[1] == f and np.hypot(*(p - u[2:])) <= 25 for u in unsure):
                    continue
                t = truth.get((v, f))
                z = zone(p, boxes[(boxes.video == v) & (boxes.frame == f)][["x1", "y1", "x2", "y2"]].to_numpy())
                s = _speed(track, f, p)
                rows.append(dict(video=v, split=C.split_of(v), true=t is not None and np.hypot(*(p - t)) <= 25, zone=z,
                                 **{n: rule(z, s) for n, rule in RULES.items()}))
    return pd.DataFrame(rows)


def touches_for(v: str) -> pd.DataFrame:
    d = pd.read_csv(C.SRC / "output" / "web" / f"{C.stem(v)}_ball_players.csv")
    return d.iloc[np.unique(np.linspace(0, len(d) - 1, PER_VIDEO).astype(int))]


def followed():
    """Yields (touch id, video, saved touch row, [(offset, box, image)]) for the player of each saved touch."""
    d = pd.read_csv(C.OUT / "tracks" / "follow.csv")
    n = 0
    for v in FOLLOW_VIDEOS:
        for r in touches_for(v).itertuples():
            g = d[d.touch == n]
            if len(g):
                imgs = dict(C.read_frames(v, sorted(int(f) for f in g.frame)))
                yield n, v, r, [(int(x.frame - r.frame), np.array([x.x1, x.y1, x.x2, x.y2]), imgs[int(x.frame)])
                                for x in g.itertuples() if int(x.frame) in imgs]
            n += 1


def follow() -> None:
    from theia.detect import PersonTracker

    out = C.OUT / "tracks" / "follow.csv"
    rows = pd.read_csv(out).values.tolist() if out.exists() else []
    model, n, done = _model(), 0, max((int(r[0]) for r in rows), default=-1)
    for v in FOLLOW_VIDEOS:
        for r in touches_for(v).itertuples():
            if n <= done:
                n += 1
                continue
            at = np.array([r.x1, r.y1, r.x2, r.y2])
            frames = [f for f in range(int(r.frame) - SPAN, int(r.frame) + SPAN + 1, STEP) if f >= 0]
            tracker, seen = PersonTracker(30 / STEP, 0.3), []
            for f, img in C.read_frames(v, frames):
                b = model.predict(img, imgsz=960, conf=0.3, classes=[0], verbose=False)[0].boxes
                seen += [(f, i, box) for box, i, _ in tracker.update(b.xyxy.numpy(), b.conf.numpy())]
            now = [(np.abs(box - at).sum(), i) for f, i, box in seen if f == int(r.frame)]
            if now:
                tid = min(now)[1]
                rows += [(n, v, f, *box) for f, i, box in seen if i == tid]
            n += 1
            pd.DataFrame(rows, columns=["touch", "video", "frame", "x1", "y1", "x2", "y2"]).to_csv(out, index=False)
        print(v, flush=True)


def _quality(crop: np.ndarray) -> float:
    import cv2

    if crop.size == 0:
        return 0.0
    return float(crop.shape[0] * np.sqrt(cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()))


def read_follow() -> None:
    import cv2
    import torch

    from theia.jersey import ParseqReader, as_text_line, contrast_boost, torso

    torch.set_num_threads(C.THREADS)
    cv2.setNumThreads(1)
    reader, rows = ParseqReader(), []
    for n, v, _, views in followed():
        for off, box, img in views:
            crop = torso(img, box)
            if crop.size == 0 or min(crop.shape[:2]) < 8:
                continue
            if crop.shape[0] < 64:
                crop = cv2.resize(crop, None, fx=64 / crop.shape[0], fy=64 / crop.shape[0], interpolation=cv2.INTER_CUBIC)
            sharp = cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
            (t1, c1), (t2, c2) = (reader.recognise(as_text_line(i)) for i in (crop, contrast_boost(crop)))
            rows.append((n, v, off, crop.shape[0], sharp, _quality(torso(img, box)), t1, c1, t2, c2))
        print(n, flush=True)
    pd.DataFrame(rows, columns=["crop", "video", "offset", "h", "sharp", "quality", "t1", "c1", "t2", "c2"]).to_csv(
        C.OUT / "tracks" / "follow_reads.csv", index=False)


def followsheets() -> None:
    """One row per touch: the 8 best-quality views of the followed player, in time order."""
    import cv2

    out, lines = C.OUT / "label", []
    for n, v, _, views in followed():
        best = sorted(views, key=lambda x: -_quality(C_torso(x[2], x[1])))[:8]
        cells = []
        for off, box, img in sorted(best, key=lambda x: x[0]):
            x1, y1, x2, y2 = box.astype(int)
            c = img[max(0, y1):y1 + int(0.6 * (y2 - y1)), max(0, x1):x2]
            s = min(150 / c.shape[1], 180 / c.shape[0])
            c = cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
            cell = np.zeros((180, 150, 3), np.uint8)
            cell[:c.shape[0], :c.shape[1]] = c
            cells.append(cell)
        cells += [np.zeros((180, 150, 3), np.uint8)] * (8 - len(cells))
        label = np.zeros((180, 60, 3), np.uint8)
        cv2.putText(label, str(n), (5, 95), 0, 0.8, (0, 255, 255), 2)
        lines.append(np.hstack([label, *cells]))
    for k in range(0, len(lines), 10):
        cv2.imwrite(str(out / f"follow_{k // 10}.png"), np.vstack(lines[k:k + 10]))


def C_torso(img, box):
    from theia.jersey import torso

    return torso(img, box)


def pick(g: pd.DataFrame, how: str, min_votes: int = 2, min_share: float = 0.5) -> int | None:
    """The number a way of choosing frames would report for one followed player."""
    import numbers_bench as N

    if how == "touch frame":
        g, min_votes = g[g.offset == 0], 1
    elif how == "touch +-0.4s, most confident (current)":
        g, min_votes = g[g.offset.abs() <= 12], 1
    elif how == "8 best frames, vote":
        g = g.nlargest(8, "quality")
    reads = [r for r in (N.decide(x) for x in g.itertuples()) if r]
    if not reads:
        return None
    if how.startswith("touch +-"):
        return max(reads, key=lambda r: r[1])[0]
    d = pd.DataFrame(reads, columns=["n", "c"]).groupby("n").c.agg(["sum", "size"])
    best = d["sum"].idxmax()
    return int(best) if d.loc[best, "size"] >= min_votes and d.loc[best, "sum"] / d["sum"].sum() >= min_share else None


STRATEGIES = ("touch frame", "touch +-0.4s, most confident (current)", "8 best frames, vote", "all frames +-2s, vote")


def score_follow() -> pd.DataFrame:
    """ref/follow.json: {"<video>:<touch frame>": number or null (unreadable)}."""
    ref = json.loads((C.REF / "follow.json").read_text())["touches"]
    ids = [f"{v}:{int(r.frame)}" for v in FOLLOW_VIDEOS for r in touches_for(v).itertuples()]
    reads = pd.read_csv(C.OUT / "tracks" / "follow_reads.csv")
    rows = []
    for how in STRATEGIES:
        for n, g in reads.groupby("crop"):
            truth = ref.get(ids[n])
            got = pick(g, how)
            rows.append(dict(strategy=how, video=g.video.iloc[0], split=C.split_of(g.video.iloc[0]), readable=truth is not None,
                             right=got is not None and got == truth, wrong=truth is not None and got is not None and got != truth,
                             on_unreadable=truth is None and got is not None))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    C.prepare()
    {"persons": persons, "follow": follow, "read": read_follow, "sheets": followsheets}[sys.argv[1]]()
