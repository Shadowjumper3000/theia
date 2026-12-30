"""Is a wider number crop safe? (#22) Plain against wide crop, per view and per track, on the same detections.

    python tools/widecrop/run.py read [minutes]   detect, track, read and draw label sheets, clip by clip (resumable)
    python tools/widecrop/run.py score            tables, from the reads and tracks.json, without and with the court filter

THEIA_SRC = checkout with footage and weights (read-only). Output goes to work/widecrop/, which is not committed.
There, videos.json maps aliases to file stems, roster.json {video: [shirt numbers]} holds scoresheet numbers,
tracks.json holds the hand labels (see score) and courts/<video>.json the court calibrations.
Sheets never show a read: label them before running score.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = Path(os.environ.get("THEIA_SRC", ROOT))
OUT = ROOT / "work" / "widecrop"
THREADS = 4
os.environ.update(YOLO_OFFLINE="true", OMP_NUM_THREADS=str(THREADS), THEIA_HOME=str(OUT / "home"))
sys.path.insert(0, str(ROOT))
os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[-THREADS:])

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from theia import who  # noqa: E402
from theia.court import Court  # noqa: E402
from theia.jersey import ParseqReader, as_text_line, contrast_boost, legible, torso  # noqa: E402

# split by video, fixed before any read. Raised end: behind the end line, off centre, high. No video is side-on.
VIDEOS = {  # video: (view, split)
    "match_b_set1": ("raised end", "tune"), "match_b_set4": ("raised end", "held"),
    "match_b_set2": ("raised end", "tune"), "match_b_set3": ("raised end", "held"),
    "match_b_set5": ("raised end", "held"), "game_1": ("endline", "tune"), "game_3": ("endline", "held"),
    "game_2": ("endline", "tune"), "game_4": ("endline", "held"), "game_5": ("endline", "held"),
    "match_a_set1": ("endline", "held"), "training_4": ("corner", "tune"), "training_5": ("corner", "held"),
}
AT = (0.5, 0.2, 0.8, 0.35, 0.65)  # where in a video's ball activity the 6 s clips are cut, one round each
CLIP_S = 6
MARGIN = {"plain": 0.22, "wide": 0.10}  # side margin of the number crop, as a share of the box width
AGREE = 0.5  # agreement confidence of theia.jersey


def stem(v: str) -> str:
    names = OUT / "videos.json"
    return json.loads(names.read_text()).get(v, v) if names.exists() else v


def crop(frame: np.ndarray, box, margin: float) -> np.ndarray:
    """theia.jersey.torso with another side margin."""
    if margin == MARGIN["plain"]:
        return torso(frame, box)
    fh, fw = frame.shape[:2]
    x1, y1, x2, y2 = np.clip(box, 0, [fw, fh, fw, fh])
    w, h = x2 - x1, y2 - y1
    return frame[int(y1 + 0.17 * h): int(y1 + 0.45 * h), int(x1 + margin * w): int(x2 - margin * w)]


def accept(t1: str, c1: float, t2: str, c2: float, agree: float = AGREE) -> tuple[int, float] | None:
    """theia.jersey.JerseyReader.read_crop's rule, applied to stored raw reads."""
    if t1 == t2 and min(c1, c2) >= agree:
        text, conf = t1, max(c1, c2)
    else:
        text, conf = (t1, c1) if c1 >= c2 else (t2, c2)
        if conf < 0.7:
            return None
    if not text.isdigit() or len(text) > 2 or not 0 < int(text) < 100 or (text == "1" and conf < 0.75):
        return None
    return int(text), conf


def recognise_batch(reader, images: list, size: int = 64) -> list[tuple[str, float]]:
    """ParseqReader.recognise for many crops at once."""
    torch, out = reader.torch, []
    for k in range(0, len(images), size):
        x = torch.stack([torch.from_numpy(cv2.cvtColor(cv2.resize(i, (128, 32), interpolation=cv2.INTER_CUBIC),
                                                       cv2.COLOR_BGR2RGB)) for i in images[k:k + size]])
        x = x.float().div(255).sub(0.5).div(0.5).permute(0, 3, 1, 2)
        with torch.inference_mode():
            logits = reader.model(x)
            block = torch.ones(logits.shape[-1], dtype=torch.bool)
            block[reader.allowed] = False
            logits[..., block] = -torch.inf
            labels, confs = reader.model.tokenizer.decode(logits.softmax(-1))
        out += [(t, float(c.prod()) if len(c) else 0.0) for t, c in zip(labels, confs)]
    return out


def clip_frames(v: str, at: float) -> tuple[int, int]:
    d = pd.read_csv(SRC / "work" / "web" / stem(v) / "candidates.csv") \
        if (SRC / "work" / "web" / stem(v) / "candidates.csv").exists() else None
    if d is None:  # never processed: spread over the video
        n = cv2.VideoCapture(video(v)).get(cv2.CAP_PROP_FRAME_COUNT)
        mid = int(n * at)
    else:
        mid = int(d.frame.sort_values().quantile(at))
    return max(0, mid - 30 * CLIP_S // 2), mid + 30 * CLIP_S // 2


def video(v: str) -> str:
    sub = "training" if v.startswith("training") else "game"
    return str(SRC / "data" / "uploads" / sub / f"{stem(v)}.mp4")


def read_clip(v: str, round_: int, det, reader) -> None:
    a, b = clip_frames(v, AT[round_])
    cap = cv2.VideoCapture(video(v))
    cap.set(cv2.CAP_PROP_POS_FRAMES, a)
    tracker, rows, images, views = who.Tracker(), [], [], {}
    for f in range(a, b):
        if (f - a) % who.STRIDE:
            cap.grab()
            continue
        ok, frame = cap.read()
        if not ok:
            break
        boxes = det.predict(frame, imgsz=who.IMGSZ, classes=[0], conf=who.DET_CONF, verbose=False)[0].boxes.xyxy
        boxes = boxes.cpu().numpy().reshape(-1, 4)
        for i, k in enumerate(tracker.update(boxes)):
            x1, y1, x2, y2 = boxes[i]
            if y2 - y1 < who.MIN_READ_H * frame.shape[0] or who.covered(boxes, i) > who.MAX_COVERED:
                continue
            for name, margin in MARGIN.items():
                c = crop(frame, boxes[i], margin)
                if 0 < c.shape[0] < 64:
                    c = cv2.resize(c, None, fx=64 / c.shape[0], fy=64 / c.shape[0], interpolation=cv2.INTER_CUBIC)
                if not legible(c, min_h=20):
                    continue
                rows.append((v, round_, k, f, name, int(y2 - y1), *boxes[i].round(1).tolist()))
                images += [as_text_line(c), as_text_line(contrast_boost(c))]
            look = frame[max(0, int(y1)):int(y1 + 0.6 * (y2 - y1)), max(0, int(x1)):int(x2)]
            if look.size:
                sharp = cv2.Laplacian(cv2.cvtColor(look, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
                views.setdefault(k, []).append(((y2 - y1) * min(sharp, 300), f, look.copy()))
    texts = recognise_batch(reader, images)
    name = f"{v}_{round_}"
    sheet(name, views)
    d = pd.DataFrame([(*m, *texts[2 * i], *texts[2 * i + 1]) for i, m in enumerate(rows)],
                     columns=["video", "round", "track", "frame", "crop", "box_h", *who.BOX, "t1", "c1", "t2", "c2"])
    d.to_csv(OUT / "clips" / f"{name}.csv", index=False)


def sheet(name: str, views: dict) -> None:
    """One row per track: its 10 largest, sharpest views. Tracks under 4 views cannot win a vote, so are skipped."""
    lines = []
    for k, seen in sorted(views.items()):
        if len(seen) < who.MIN_VOTES:
            continue
        cells = []
        for _, _, img in sorted(seen, key=lambda x: -x[0])[:10]:
            s = min(130 / img.shape[1], 170 / img.shape[0])
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
            cell = np.zeros((170, 130, 3), np.uint8)
            cell[:img.shape[0], :img.shape[1]] = img
            cells.append(cell)
        cells += [np.zeros((170, 130, 3), np.uint8)] * (10 - len(cells))
        label = np.zeros((170, 60, 3), np.uint8)
        cv2.putText(label, str(k), (5, 90), 0, 0.8, (0, 255, 255), 2)
        lines.append(np.hstack([label, *cells]))
    for p in range(0, len(lines), 8):
        cv2.imwrite(str(OUT / "sheets" / f"{name}_{p // 8}.jpg"), np.vstack(lines[p:p + 8]))


def read(minutes: float) -> None:
    import torch
    from ultralytics import YOLO

    torch.set_num_threads(THREADS)
    cv2.setNumThreads(1)
    weights = SRC / "models" / "yolo11s.pt"
    if not weights.exists():
        raise FileNotFoundError(f"{weights}: refusing to run, Ultralytics would download it")
    if not (OUT / "home" / "models" / "torch").exists():
        shutil.copytree(SRC / "models" / "torch", OUT / "home" / "models" / "torch")
    det, reader, t0 = YOLO(str(weights)), ParseqReader(), time.time()
    for round_ in range(len(AT)):
        for v in VIDEOS:
            if (OUT / "clips" / f"{v}_{round_}.csv").exists():
                continue
            if time.time() - t0 > minutes * 60:
                return
            read_clip(v, round_, det, reader)
            print(v, round_, f"{(time.time() - t0) / 60:.1f} min", flush=True)


def courts_keep(d: pd.DataFrame) -> np.ndarray:
    """who.in_play for every stored read; videos without a calibration keep everything."""
    keep = np.ones(len(d), bool)
    for v in d.video.unique():
        path = OUT / "courts" / f"{v}.json"
        if path.exists():
            at = (d.video == v).to_numpy()
            keep[at] = who.in_play(d.loc[at, who.BOX].to_numpy(float), Court.load(path))
    return keep


def score() -> None:
    """tracks.json {"<video>_<round>:<track>": number, 0 (no number on this person: any read is
    wrong), null (never legible) or "x" (two people in it)}."""
    ref = json.loads((OUT / "tracks.json").read_text())["tracks"]
    rosters = json.loads((OUT / "roster.json").read_text()) if (OUT / "roster.json").exists() else {}
    d = pd.concat([pd.read_csv(p, dtype={"t1": str, "t2": str}) for p in sorted((OUT / "clips").glob("*.csv"))])
    d[["t1", "t2"]] = d[["t1", "t2"]].fillna("")
    d["key"] = d.video + "_" + d["round"].astype(str) + ":" + d.track.astype(str)
    d = d[d.key.isin(ref) & (d.key.map(ref) != "x")]

    def judge(video: str, key: str, number: int) -> str:
        if ref[key] is not None:
            return "right" if number == ref[key] else "wrong"
        roster = rosters.get(video)
        return "wrong" if roster and number not in roster else "unresolved"

    for title_, keep in (("no court filter", np.ones(len(d), bool)), ("court filter", courts_keep(d))):
        views, tracks = [], []
        for (key, name), g in d[keep].groupby(["key", "crop"]):
            v = g.video.iloc[0]
            reads = [r for r in (accept(x.t1, x.c1, x.t2, x.c2) for x in g.itertuples()) if r]
            base = dict(split=VIDEOS[v][1], view=VIDEOS[v][0], crop=name, video=v, key=key)
            views += [dict(base, verdict=judge(v, key, n), number=n) for n, _ in reads]
            vote = who.decide(reads)
            if vote["state"] == "confirmed":
                tracks.append(dict(base, verdict=judge(v, key, vote["number"]), number=vote["number"]))
        print(f"\n## {title_}")
        for title, rows in (("single views", views), (f"tracks (who.py vote {who.MIN_VOTES}/{who.MIN_SHARE})", tracks)):
            t = pd.DataFrame(rows)
            print(f"\n{title}\n", t.groupby(["split", "crop", "verdict"]).size().unstack(fill_value=0))
            print(t.groupby(["view", "crop", "verdict"]).size().unstack(fill_value=0))
        t = pd.DataFrame(tracks)
        right = t[t.verdict == "right"]
        print("\ndistinct players named right\n", right.drop_duplicates(["crop", "video", "number"])
              .groupby(["split", "crop"]).size())
        wrong = t[(t.verdict != "right") & (t["crop"] == "plain")]
        print("\nnot right, plain crop\n", wrong[["split", "key", "verdict", "number"]].to_string(index=False))
    labelled = pd.Series({k: n for k, n in ref.items() if n != "x" and k in set(d.key)})
    print(f"\ntracks judged: {len(labelled)}, with a legible number: {labelled.notna().sum()}")


if __name__ == "__main__":
    if sys.argv[1] == "read":
        read(float(sys.argv[2]) if len(sys.argv) > 2 else 150)
    else:
        score()
