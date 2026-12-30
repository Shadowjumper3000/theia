"""Tracking and jersey numbers on one 8 s rally clip per video.

`detect`: person boxes on every frame (cached). `sheets`: torso crops of the near players to label by eye
(ref/numbers.json). `read`: every crop variant through PARSeq (cached).
score_tracks() / score_numbers() make the tables.
"""
from __future__ import annotations

import json
import sys
import time

import common as C  # first: thread limits must be set before numpy loads
import numpy as np
import pandas as pd

CLIP = 240
FPS = 30000 / 1001
IMGSZ = 1920  # the product default
MIN_H = 100  # px; players below this are not offered for labelling
VIEWS_PER_TRACK = 6
# chest window as fractions of the person box: top, bottom, side margin
WINDOWS = {"current": (0.17, 0.45, 0.22), "tall": (0.15, 0.55, 0.22), "wide": (0.17, 0.45, 0.10),
           "tight": (0.20, 0.42, 0.28)}


def clip_start(v: str) -> int:
    import balls

    return balls.clips(v)[0][0]


def detect() -> None:
    import cv2
    import torch
    from ultralytics import YOLO

    torch.set_num_threads(C.THREADS)
    cv2.setNumThreads(1)
    model = YOLO(C.YOLO)
    out = C.OUT / "tracks"
    out.mkdir(parents=True, exist_ok=True)
    for v in C.TUNE + C.HELD:
        p = out / f"det_{v}.csv"
        if p.exists():
            continue
        a, rows, t = clip_start(v), [], time.time()
        for f, img in C.read_frames(v, range(a, a + CLIP)):
            r = model.predict(img, imgsz=IMGSZ, conf=0.1, classes=[0], verbose=False)[0].boxes
            rows += [(f, *b, c) for b, c in zip(r.xyxy.tolist(), r.conf.tolist())]
        pd.DataFrame(rows, columns=["frame", "x1", "y1", "x2", "y2", "conf"]).to_csv(p, index=False)
        print(v, round((time.time() - t) / CLIP, 2), "s/frame", flush=True)


def track(v: str, stride: int = 1, activation: float = 0.3, buffer_s: float = 2.0, match: float = 0.8,
          person_conf: float | None = None) -> pd.DataFrame:
    from theia.detect import PersonTracker

    d = pd.read_csv(C.OUT / "tracks" / f"det_{v}.csv")
    a = clip_start(v)
    t = PersonTracker(FPS / stride, activation, buffer_s, match)
    rows = []
    by = dict(tuple(d[d.conf >= (person_conf or activation)].groupby("frame")))
    for f in range(a, a + CLIP, stride):
        g = by.get(f)
        xyxy = np.empty((0, 4)) if g is None else g[["x1", "y1", "x2", "y2"]].to_numpy(float)
        conf = np.empty(0) if g is None else g.conf.to_numpy(float)
        rows += [(f, i, *b) for b, i, _ in t.update(xyxy, conf)]
    return pd.DataFrame(rows, columns=["frame", "track_id", "x1", "y1", "x2", "y2"])


def views(v: str) -> pd.DataFrame:
    """Up to VIEWS_PER_TRACK large boxes per near-enough track of the current settings, spread in time."""
    d = track(v)
    d = d.assign(h=d.y2 - d.y1)
    picked = []
    for tid, g in d[d.h >= MIN_H].groupby("track_id"):
        if len(g) < 15:
            continue
        for part in np.array_split(g.sort_values("frame").index.to_numpy(), VIEWS_PER_TRACK):
            picked.append(g.loc[g.loc[part].h.idxmax()])
    return pd.DataFrame(picked).astype({"frame": int, "track_id": int}).reset_index(drop=True)


def window(img: np.ndarray, box, name: str) -> np.ndarray:
    top, bottom, side = WINDOWS[name]
    H, W = img.shape[:2]
    x1, y1, x2, y2 = np.clip(box, 0, [W, H, W, H])
    w, h = x2 - x1, y2 - y1
    return img[int(y1 + top * h): int(y1 + bottom * h), int(x1 + side * w): int(x2 - side * w)]


def crops():
    """Yields (crop id, video, view row, image of the whole frame, the 5 neighbouring frames)."""
    n = 0
    for v in C.TUNE + C.HELD:
        rows = views(v)
        need = sorted({int(f) + k for f in rows.frame for k in range(-2, 3)})
        imgs = dict(C.read_frames(v, [f for f in need if f >= 0]))
        for r in rows.itertuples():
            yield n, v, r, imgs[r.frame], [imgs[r.frame + k] for k in range(-2, 3) if r.frame + k in imgs]
            n += 1


def sheets() -> None:
    import cv2

    out = C.OUT / "label"
    out.mkdir(parents=True, exist_ok=True)
    cells, index = [], []
    for n, v, r, img, _ in crops():
        box = np.array([r.x1, r.y1, r.x2, r.y2]).astype(int)
        c = img[max(0, box[1]):box[1] + int(0.6 * (box[3] - box[1])), max(0, box[0]):box[2]]
        s = min(150 / c.shape[1], 180 / c.shape[0])
        c = cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
        cell = np.zeros((196, 150, 3), np.uint8)
        cell[16:16 + c.shape[0], :c.shape[1]] = c
        cv2.putText(cell, f"{n} t{r.track_id}", (2, 13), 0, 0.45, (0, 255, 255), 1)
        cells.append(cell)
        index.append([v, int(r.frame), int(r.track_id), float(r.h), int((r.x1 + r.x2) / 2), int(r.y1)])
    (out / "number_index.json").write_text(json.dumps(index))
    for k in range(0, len(cells), 60):
        page = cells[k:k + 60]
        page += [np.zeros_like(cells[0])] * (-len(page) % 10)
        cv2.imwrite(str(out / f"num_{k // 60}.png"), np.vstack([np.hstack(page[i:i + 10]) for i in range(0, len(page), 10)]))
    print(len(cells), "crops")


def separability(gray: np.ndarray) -> float:
    """Otsu's between-class share of the variance: how cleanly a channel splits into shirt and digits (0..1)."""
    import cv2

    t = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[0]
    hi = gray > t
    if not hi.any() or hi.all():
        return 0.0
    w = hi.mean()
    return float(w * (1 - w) * (gray[hi].mean() - gray[~hi].mean()) ** 2 / (gray.var() + 1e-9))


def preprocessed(crop: np.ndarray) -> dict[str, np.ndarray]:
    """Variants for low-contrast print. "auto" is the channel the crop itself separates best in, so no team
    colour is assumed; "auto-invert" turns light digits on a darker shirt into dark on light."""
    import cv2

    grey = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    channels = {"blue": crop[:, :, 0], "sat": cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)[:, :, 1],
                "labb": cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)[:, :, 2]}

    def stretch(g):
        lo, hi = np.percentile(g, (2, 98))
        return np.clip((g - lo) * (255 / max(1.0, hi - lo)), 0, 255).astype(np.uint8)

    best = stretch(max([grey, *channels.values()], key=separability))
    minority_light = (best > 127).mean() < 0.5  # digits are the smaller area
    out = {**{k: stretch(v) for k, v in channels.items()}, "stretch": stretch(grey), "auto": best,
           "auto-invert": 255 - best if minority_light else best}
    return {k: cv2.cvtColor(v, cv2.COLOR_GRAY2BGR) for k, v in out.items()}


def shirt(crop: np.ndarray) -> str:
    """Coarse shirt colour of a chest crop, for splitting the results."""
    import cv2

    h, sat, val = np.median(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3), axis=0)
    if val < 70:
        return "dark"
    if sat < 70:
        return "white" if val > 110 else "dark"
    return "red" if h < 12 or h > 165 else ("green" if h < 90 else "blue")


def recognise_batch(reader, images: list) -> list[tuple[str, float]]:
    """ParseqReader.recognise for many crops at once (several times faster on CPU)."""
    import cv2

    if not images:
        return []
    torch = reader.torch
    x = torch.stack([torch.from_numpy(cv2.cvtColor(cv2.resize(i, (128, 32), interpolation=cv2.INTER_CUBIC),
                                                   cv2.COLOR_BGR2RGB)) for i in images])
    x = x.float().div(255).sub(0.5).div(0.5).permute(0, 3, 1, 2)
    with torch.inference_mode():
        logits = reader.model(x)
        block = torch.ones(logits.shape[-1], dtype=torch.bool)
        block[reader.allowed] = False
        logits[..., block] = -torch.inf  # digits only
        labels, confs = reader.model.tokenizer.decode(logits.softmax(-1))
    return [(t, float(c.prod()) if len(c) else 0.0) for t, c in zip(labels, confs)]


def read() -> None:
    """Raw PARSeq text and confidence of the plain and boosted crop for every window / upscale / fusion."""
    import cv2
    import torch

    from theia.jersey import ParseqReader, as_text_line, contrast_boost

    torch.set_num_threads(C.THREADS)
    cv2.setNumThreads(1)
    reader = ParseqReader()
    rows, meta, batch = [], [], []
    judged = set(labelled().crop)  # reading crops nobody labelled would score nothing

    def flush() -> None:
        texts = recognise_batch(reader, batch)
        rows.extend((*m, *texts[2 * i], *texts[2 * i + 1], colour) for i, (*m, colour) in enumerate(meta))
        meta.clear()
        batch.clear()

    # preprocessing first, the other crop windows second; each pass is saved, so a stopped run keeps the first
    for windows_pass in (False, True):
        for n, v, r, img, around in crops():
            if n not in judged:
                continue
            box = [r.x1, r.y1, r.x2, r.y2]
            variants = {w: window(img, box, w) for w in WINDOWS}
            c = variants["current"]
            if c.size:
                variants["current+up64"] = c if c.shape[0] >= 64 else cv2.resize(
                    c, None, fx=64 / c.shape[0], fy=64 / c.shape[0], interpolation=cv2.INTER_CUBIC)
            fused = [cv2.resize(x, (96, 96), interpolation=cv2.INTER_CUBIC)
                     for x in (window(i, box, "current") for i in around) if x.size]
            if c.size and min(c.shape[:2]) >= 8:
                variants.update({f"pre:{k}": x for k, x in preprocessed(variants["current+up64"]).items()})
            colour = shirt(c) if c.size else ""
            if fused:
                variants["current+fused5"] = np.median(np.stack(fused), axis=0).astype(np.uint8)
            for name, crop in variants.items():
                if (name in ("tall", "wide", "tight", "current+fused5")) != windows_pass:
                    continue
                if crop.size == 0 or min(crop.shape[:2]) < 8:
                    continue
                sharp = cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
                if name.startswith("pre:"):  # legibility is judged on the plain crop, not on the stretched one
                    base = variants["current+up64"]
                    sharp = cv2.Laplacian(cv2.cvtColor(base, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
                meta.append((n, name, crop.shape[0], sharp, colour))
                batch += [as_text_line(crop), as_text_line(contrast_boost(crop))]
            if len(batch) >= 64:
                flush()
                print(n, flush=True)
        flush()
        pd.DataFrame(rows, columns=["crop", "variant", "h", "sharp", "t1", "c1", "t2", "c2", "shirt"]).to_csv(
            C.OUT / "tracks" / "reads.csv", index=False)


def decide(r, agree: float = 0.3, single: float = 0.7, one: float = 0.75, min_h: int = 20,
           min_sharp: float = 30.0) -> tuple[int, float] | None:
    """theia.jersey.read_crop's acceptance rule with its thresholds exposed, applied to cached raw reads. The
    defaults are the rule as it was before this benchmark (read_crop now uses agree=0.5)."""
    if r.h < min_h or r.sharp < min_sharp:
        return None
    t1, t2 = ("" if pd.isna(t) else str(int(float(t))) for t in (r.t1, r.t2))
    if t1 == t2 and min(r.c1, r.c2) >= agree:
        text, conf = t1, max(r.c1, r.c2)
    else:
        text, conf = (t1, r.c1) if r.c1 >= r.c2 else (t2, r.c2)
        if conf < single:
            return None
    if not text or not 0 < int(text) < 100 or (text == "1" and conf < one):
        return None
    return int(text), conf


def labelled() -> pd.DataFrame:
    """ref/numbers.json: [video, frame, box centre x, box top y, number or null (unreadable)] of the judged crops,
    matched by position to this run's crops. Crops without an entry (not a player, never judged) drop out."""
    ref = json.loads((C.REF / "numbers.json").read_text())["crops"]
    index = json.loads((C.OUT / "label" / "number_index.json").read_text())
    rows = []
    for i, (v, f, tid, h, x, y) in enumerate(index):
        near = [(abs(x - rx) + abs(y - ry), n) for rv, rf, rx, ry, n in ref if rv == v and rf == f]
        if near and min(near, key=lambda a: a[0])[0] <= 30:
            rows.append(dict(crop=i, video=v, split=C.split_of(v), view=C.VIEW[v], track=tid, box_h=h,
                             truth=min(near, key=lambda a: a[0])[1]))
    return pd.DataFrame(rows)


def score_numbers(rule: dict | None = None) -> pd.DataFrame:
    """One row per (variant, crop): what was read and whether it matches."""
    reads = pd.read_csv(C.OUT / "tracks" / "reads.csv")
    got = [decide(r, **(rule or {})) for r in reads.itertuples()]
    reads["number"] = [g[0] if g else np.nan for g in got]
    reads["conf"] = [g[1] if g else 0.0 for g in got]
    lab = labelled()
    out = []
    shirts = reads.drop_duplicates("crop")[["crop", "shirt"]]
    both = reads[reads.variant.isin(["current+up64", "pre:auto"])]
    # vote of two: the plain crop and the auto channel, the more confident read wins
    vote = both.sort_values("conf", ascending=False).drop_duplicates("crop").assign(variant="vote plain+auto")
    for name, g in [*reads.groupby("variant"), ("vote plain+auto", vote)]:
        out.append(lab.merge(g[["crop", "number", "conf"]], on="crop", how="left")
                   .merge(shirts, on="crop", how="left").assign(variant=name))
    return pd.concat(out, ignore_index=True)


def vote_tracks(d: pd.DataFrame, min_votes: int, min_share: float) -> dict:
    """Per track with a labelled number: was a number given, and was it right."""
    right = wrong = none = 0
    for _, g in d.groupby(["video", "track"]):
        truth = g.truth.dropna()
        reads = g.dropna(subset=["number"])
        v = reads.groupby("number").conf.agg(["sum", "size"])
        pick = None
        if len(v):
            best = v["sum"].idxmax()
            if v.loc[best, "size"] >= min_votes and v.loc[best, "sum"] / v["sum"].sum() >= min_share:
                pick = int(best)
        if truth.empty:
            continue
        t = int(truth.mode().iloc[0])
        if pick is None:
            none += 1
        elif pick == t:
            right += 1
        else:
            wrong += 1
    return {"right": right, "wrong": wrong, "no_number": none}


def score_tracks() -> pd.DataFrame:
    """Proxies (there are no ground-truth tracks): track ids against people per frame (fewer ids for the same
    people = less fragmentation), median length, and the share of boxes in tracks of at least 3 s."""
    base = dict(stride=1, activation=0.3, buffer_s=2.0, match=0.8)
    grid = [base] + [{**base, k: x} for k, vals in (("stride", (2, 3)), ("activation", (0.15, 0.5)),
                                                    ("buffer_s", (0.5, 4.0)), ("match", (0.7, 0.9))) for x in vals]
    rows = []
    for g in grid:
        for v in C.TUNE + C.HELD:
            d = track(v, **g)
            # every person, spectators included: a "moving players only" filter dropped players waiting for a serve
            n = d.groupby("track_id").size() * g["stride"]
            rows.append(dict(g, video=v, split=C.split_of(v), view=C.VIEW[v], tracks=len(n),
                             per_frame=d.groupby("frame").size().mean(), median_s=n.median() / FPS,
                             long_share=n[n >= 3 * FPS].sum() / n.sum()))
    return pd.DataFrame(rows)


def score_switches(matches=(0.7, 0.8, 0.9)) -> pd.DataFrame:
    """Identity-switch proxy: share of boxes whose coarse shirt colour differs from their track's majority colour.
    Absolute values include lighting noise; only the difference between settings means anything."""
    rows = []
    for v in C.TUNE + C.HELD:
        tracks = {m: track(v, match=m) for m in matches}
        a = clip_start(v)
        colour = {}
        want = {m: d.assign(key=list(zip(d.frame, d.x1.round(), d.y1.round()))) for m, d in tracks.items()}
        for f, img in C.read_frames(v, range(a, a + CLIP)):
            for d in want.values():
                for r in d[d.frame == f].itertuples():
                    if r.key not in colour:
                        c = window(img, [r.x1, r.y1, r.x2, r.y2], "current")
                        colour[r.key] = shirt(c) if c.size else ""
        for m, d in want.items():
            d = d.assign(colour=d.key.map(colour))
            off = d.groupby("track_id").colour.agg(lambda c: int((c != c.mode().iloc[0]).sum()))
            rows.append(dict(match=m, video=v, split=C.split_of(v), off=int(off.sum()), boxes=len(d)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    C.prepare()
    {"detect": detect, "sheets": sheets, "read": read}[sys.argv[1]]()
