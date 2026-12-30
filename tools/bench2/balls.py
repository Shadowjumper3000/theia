"""Ball models on short rally clips.

`run <tune|held|all>`: every model over every clip (cached per model and clip).
`sheets`: crops of what the models proposed on sampled frames, to judge by eye (ref/ball.json).
`score()`: hand-labelled touch recall (labelled videos) and ball recall / precision (all views).
"""
from __future__ import annotations

import json
import sys
import time

import common as C  # first: thread limits must be set before numpy loads
import numpy as np
import pandas as pd

from theia.vballnet import decode_grid

CLIP_FRAMES = 900  # per video
THRESHOLDS = (0.3, 0.5, 0.7)
FPS = 30000 / 1001
JUDGE_PER_VIDEO = 30
FULL_RATE = ("game_1", "game_3")  # 3-frame nets also run a window on every frame here


def videos(split: str = "all") -> list[str]:
    tune, held = C.TUNE + C.BALL_ONLY["tune"], C.HELD + C.BALL_ONLY["held"]
    return {"tune": tune, "held": held, "all": tune + held}[split]


def labels(v: str) -> pd.DataFrame | None:
    p = C.SRC / "input" / "web" / f"{C.stem(v)}_touch_labels.csv"
    if not p.exists():
        return None
    d = pd.read_csv(p)
    return d[(d.frame == d.group) & ~d.label.isin(["no-touch", "point", "ignore"])]


def clips(v: str) -> list[tuple[int, int]]:
    """[start, end) windows. Labelled videos: rallies with 3+ touches; else around ball activity."""
    h = labels(v)
    f = sorted(h.frame) if h is not None else C.activity_frames(v)
    groups: list[list[int]] = [[f[0]]]
    for x in f[1:]:
        if x - groups[-1][-1] <= 3.5 * FPS:
            groups[-1].append(x)
        else:
            groups.append([x])
    good = [g for g in groups if len(g) >= 3]
    if len(good) < 3:  # evenly spaced activity (never-processed video): 10 s windows
        good = [[f[int(i)]] + [f[int(i)] + 240] for i in np.linspace(0.15, 0.85, 3) * (len(f) - 1)]
    out, total = [], 0
    n = max(1, len(good) // 8)
    for g in good[::n]:
        a, b = max(0, int(g[0] - 2 * FPS)), int(g[-1] + 2 * FPS)
        if out and a < out[-1][1]:
            continue
        b = min(b, a + CLIP_FRAMES - total)
        out.append((a, b))
        total += b - a
        if total >= CLIP_FRAMES - 60:
            break
    return out


class Model:
    """Prepared-frame buffering and decoding for the three output formats; `n` frames per call."""

    def __init__(self, name: str):
        import cv2
        import onnxruntime as ort

        self.cv2, self.name = cv2, name
        o = ort.SessionOptions()
        three = "3f" in name
        o.intra_op_num_threads = 2 if three else C.THREADS  # measured faster for the small nets on a busy host
        o.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.s = ort.InferenceSession(str(C.BALL_MODELS[name]), o, providers=["CPUExecutionProvider"])
        self.inp = self.s.get_inputs()[0]
        self.H, self.W = self.inp.shape[-2:] if isinstance(self.inp.shape[-1], int) else (288, 512)
        self.n = 3 if name.endswith("3f") or "3f " in name else 9
        self.colour = name.endswith("3f") or "3f " in name or name.startswith("RAVEL")

    def prep(self, f):
        cv2 = self.cv2
        interp = cv2.INTER_AREA if self.name.startswith("RAVEL") else cv2.INTER_LINEAR
        r = cv2.resize(f, (self.W, self.H), interpolation=interp)
        if self.colour:
            return cv2.cvtColor(r, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)
        return cv2.cvtColor(r, cv2.COLOR_BGR2GRAY)[None]

    def _blob(self, h: np.ndarray, thr: float):
        cv2 = self.cv2
        cs = cv2.findContours((h > thr).astype(np.uint8), 0, 2)[0]
        if not cs:
            return None
        x, y, w, hh = cv2.boundingRect(max(cs, key=cv2.contourArea))
        return (x + w / 2) / h.shape[1], (y + hh / 2) / h.shape[0], float(h.max())

    def __call__(self, clip: list[np.ndarray]) -> list[dict]:
        """Per output frame {threshold: (x, y, conf) in 0..1 or None}. 3-frame nets answer for all three."""
        x = np.concatenate(clip).astype(np.float32)[None] / 255
        if self.n == 9 and self.colour:
            x = np.stack(clip).astype(np.float32)[None] / 255
        out = dict(zip([q.name for q in self.s.get_outputs()], self.s.run(None, {self.inp.name: x})))
        if self.n == 3:
            return [{t: self._blob(h, t) for t in THRESHOLDS} for h in next(iter(out.values()))[0]]
        if "heatmaps" in out:
            return [{t: self._blob(h, t) for t in THRESHOLDS} for h in out["heatmaps"][0][:9]]
        if "ball_grid" in out:  # RAVEL: 9 x (confidence, x offset, y offset) x rows x columns
            g = out["ball_grid"][0]
            peaks = decode_grid(np.concatenate([g, g[:, 2:]], axis=1))
        else:
            peaks = decode_grid(out["grid"][0])
        res = [{t: p if p[2] >= t else None for t in THRESHOLDS} for p in peaks]
        return res


def infer(model: Model, frames: list[tuple[int, np.ndarray]], every: int = 1) -> tuple[list, float]:
    """frames: (index, prepared). -> rows (frame, thr, x, y, conf, head) normalised, seconds in the network.
    3-frame nets: a window ends on every `every`-th frame and all three heads are kept (-1 for 9-frame nets)."""
    rows, secs = [], 0.0
    ends = range(every - 1, len(frames), every) if model.n == 3 else range(0, len(frames), 9)
    for i in ends:
        if model.n == 3:
            group = [frames[max(0, i - 2)], frames[max(0, i - 1)], frames[i]]
        else:
            group = frames[i:i + 9]
        clip = [p for _, p in group]
        clip += [clip[-1]] * (model.n - len(clip))
        t = time.time()
        res = model(clip)
        secs += time.time() - t
        for h, ((f, _), r) in enumerate(zip(group, res)):
            rows += [(f, thr, *p, h if model.n == 3 else -1) for thr, p in r.items() if p]
    return rows, secs


def roi(v: str, W: int, H: int) -> tuple[int, int, int, int]:
    """View-adaptive crop: the horizontal span of the confident person boxes, everything above the lowest feet."""
    import players as P

    frames = P.load(v, "1280")["frames"]
    d = np.concatenate([np.array(x).reshape(-1, 6) for x in frames.values()])
    d = d[(d[:, 5] == 0) & (d[:, 4] >= 0.4)]
    x0, x1 = np.percentile(d[:, 0], 2), np.percentile(d[:, 2], 98)
    return int(max(0, x0 - 0.03 * W)), 0, int(min(W, x1 + 0.03 * W)), int(min(H, np.percentile(d[:, 3], 98)))


def run_one(name: str, v: str, stride: int = 1, crop: bool = False) -> None:
    tag = f"{name.split()[0]}{'@roi' if crop else ''}_{30 // stride}_{v}"
    out = C.OUT / "balls2" / f"{tag}.csv"
    if out.exists():
        return
    model = run_one.cache.get(name) or run_one.cache.setdefault(name, Model(name))
    rows, secs, n = [], 0.0, 0
    for a, b in clips(v):
        frames, box = [], None
        for f, img in C.read_frames(v, range(a, b, stride)):
            if crop:
                box = box or roi(v, img.shape[1], img.shape[0])
                img = img[box[1]:box[3], box[0]:box[2]]
            size = img.shape[1], img.shape[0]
            frames.append((f, model.prep(img)))
        # every window only on two videos: it is slow and its single new fact is the value of 30 fps
        r, s = infer(model, frames, 1 if v in FULL_RATE else 3)
        ox, oy = box[:2] if box else (0, 0)
        rows += [(f, t, x * size[0] + ox, y * size[1] + oy, c, h) for f, t, x, y, c, h in r]
        secs, n = secs + s, n + len(frames)
    pd.DataFrame(rows, columns=["frame", "thr", "x", "y", "conf", "head"]).to_csv(out, index=False)
    out.with_suffix(".json").write_text(json.dumps({"secs_per_frame": secs / n, "frames": n}))
    print(tag, n, "frames", round(secs / n, 3), "s/frame", flush=True)


run_one.cache = {}


def run(split: str) -> None:
    import cv2

    cv2.setNumThreads(1)
    (C.OUT / "balls2").mkdir(parents=True, exist_ok=True)
    names = list(C.BALL_MODELS)
    for name in [n for n in names if not n.startswith("RAVEL")]:
        for v in videos(split):
            run_one(name, v)
    if split != "held":
        for name in (n for n in names if "9f" in n and not n.startswith("RAVEL")):
            for stride in (2, 3):
                run_one(name, "game_1", stride)
        for v in C.TUNE:
            run_one("GridV3-9f", v, crop=True)
        run_one([n for n in names if n.startswith("RAVEL")][0], "game_1")


def proposals(tag: str, v: str, thr: float) -> pd.DataFrame | None:
    p = C.OUT / "balls2" / f"{tag}_{v}.csv"
    if not p.exists():
        return None
    d = pd.read_csv(p)
    return d[d.thr == thr]


def track_of(tag: str, v: str, thr: float, mode: str) -> list[tuple[tuple[int, int], pd.DataFrame]]:
    """Per clip the rows the pipeline would see. Modes: "all" (9-frame nets), and for 3-frame nets "30" (a window
    per frame, last head), "10" (a window every 3rd frame, last head, interpolated: the current default) and
    "3head" (the same windows, all three heads: every frame at the cost of "10")."""
    from theia.vballnet import fill_stride

    d = proposals(tag, v, thr)
    out = []
    for a, b in clips(v):
        c = d[d.frame.between(a, b - 1)]
        at = (c.frame - a) % 3
        if mode == "30":
            c = c[c["head"] == 2]
        elif mode == "10":
            c = c[(c["head"] == 2) & (at == 2)]
        elif mode == "3head":
            c = c[c["head"] == at]
        c = c.assign(w=0.0, h=0.0)[["frame", "x", "y", "w", "h", "conf"]].sort_values("frame")
        step = 3 if mode == "10" else 30 // int(tag.rsplit("_", 1)[1])  # 9-frame nets run at 15 / 10 fps
        out.append(((a, b), fill_stride(c.reset_index(drop=True), step)))
    return out


def pipeline_input(tag: str, v: str, thr: float, mode: str) -> list[tuple[tuple[int, int], pd.DataFrame]]:
    """track_of, or for two-model tags: "a+b" pools the candidates (the ball tracker picks per frame), "a>b" is
    what theia.vballnet.prefer does (b's row where b has one, else a's)."""
    from theia.vballnet import prefer

    if ">" in tag:
        a, b = tag.split(">")
        return [(w, prefer(y, x)) for (w, x), (_, y) in zip(track_of(a, v, thr, mode), track_of(b, v, thr, "all"))]
    if "+" not in tag:
        return track_of(tag, v, thr, mode)
    a, b = tag.split("+")
    return [(w, pd.concat([x, y], ignore_index=True)) for (w, x), (_, y) in
            zip(track_of(a, v, thr, mode), track_of(b, v, thr, "all"))]


def configs() -> list[tuple[str, str, str, float]]:
    """(label, file tag, mode, threshold)."""
    out = []
    for n in C.BALL_MODELS:
        s = n.split()[0]
        for t in THRESHOLDS:
            if "3f" in n:
                out += [(f"{s} {m} t{t}", f"{s}_30", m, t) for m in ("10", "3head", "30")]
            else:
                out += [(f"{s} @{r} t{t}", f"{s}_{r}", "all", t) for r in (30, 15, 10)]
    out += [(f"{a}+GridV3 {m} t{t}", f"{a}-3f_30+GridV3-9f_30", m, t) for a in ("V1", "FastV1") for m in ("10", "3head")
            for t in THRESHOLDS]
    out += [(f"{a}>GridV3 {m} t{t}", f"{a}-3f_30>GridV3-9f_30", m, t) for a in ("V1", "FastV1") for m in ("10", "3head")
            for t in THRESHOLDS]
    out += [(f"GridV3@roi @30 t{t}", "GridV3-9f@roi_30", "all", t) for t in THRESHOLDS]
    return out


def judged_frames(v: str) -> list[int]:
    f = [x for a, b in clips(v) for x in range(a, b)]
    return [f[int(i)] for i in np.linspace(0, len(f) - 1, JUDGE_PER_VIDEO)]


def clusters(v: str, f: int) -> list[np.ndarray]:
    """Distinct places any model (30 fps, threshold 0.3) put the ball in this frame."""
    pts: list[np.ndarray] = []
    for n in C.BALL_MODELS:
        d = proposals(f"{n.split()[0]}_30", v, 0.3)
        if d is None:
            continue
        for p in d[d.frame == f][["x", "y"]].to_numpy():
            if all(np.hypot(*(p - q)) > 25 for q in pts):
                pts.append(p)
    return pts


def sheets() -> None:
    import cv2

    out = C.OUT / "label"
    out.mkdir(parents=True, exist_ok=True)
    index, cells = [], []
    for v in videos():
        for f, img in C.read_frames(v, judged_frames(v)):
            for p in clusters(v, f):
                x, y = p.astype(int)
                pad = cv2.copyMakeBorder(img, 48, 48, 48, 48, cv2.BORDER_CONSTANT)
                c = cv2.resize(pad[y:y + 96, x:x + 96], (192, 192), interpolation=cv2.INTER_CUBIC)
                cv2.drawMarker(c, (96, 96), (0, 255, 255), cv2.MARKER_CROSS, 8, 1)
                cv2.putText(c, str(len(index)), (3, 16), 0, 0.55, (0, 255, 255), 1)
                cells.append(c)
                index.append([v, f, float(p[0]), float(p[1])])
    (out / "ball_index.json").write_text(json.dumps(index))
    for k in range(0, len(cells), 80):
        page = cells[k:k + 80]
        page += [np.zeros_like(cells[0])] * (-len(page) % 10)
        cv2.imwrite(str(out / f"ball_{k // 80}.png"), np.vstack([np.hstack(page[i:i + 10]) for i in range(0, len(page), 10)]))
    print(len(cells), "crops")


def score_touches() -> pd.DataFrame:
    from dataclasses import replace

    from theia.ball import build_ball_track
    from theia.events import detect_contacts
    from theia.settings import Settings

    s = Settings()
    rows = []
    for label, tag, mode, thr in configs():
        for v in videos():
            h = labels(v)
            if h is None or proposals(tag.replace(">", "+").split("+")[0], v, thr) is None or (mode == "30" and v not in FULL_RATE):
                continue
            found = total = cands = seen = n = 0
            for (a, b), balls in pipeline_input(tag, v, thr, mode):
                track = build_ball_track(balls, a, b, 1080, FPS, s)
                c = detect_contacts(track, a, FPS, 1080, pd.DataFrame(), None, replace(s, contact_dv=s.candidate_dv))
                cf = np.array([x.frame for x in c] or [-10**9])
                t = h[h.frame.between(a, b - 1)].frame
                found += sum(np.abs(cf - x).min() <= 0.5 * FPS for x in t)
                total += len(t)
                cands += len(c)
                seen += int(np.isfinite(track[:, 0]).sum())
                n += b - a
            rows.append(dict(config=label, video=v, split=C.split_of(v), view=C.VIEW[v], found=found, touches=total,
                             candidates=cands, tracked=seen, frames=n))
    return pd.DataFrame(rows)


def reference() -> tuple[dict, list]:
    """ref/ball.json -> {(video, frame): position}, [(video, frame, x, y) too unclear to count either way]."""
    ref = json.loads((C.REF / "ball.json").read_text())
    return {(v, f): np.array([x, y]) for v, f, x, y in ref["balls"]}, ref["unsure"]


def score_positions() -> pd.DataFrame:
    """Ball recall / precision on the judged frames."""
    from theia.ball import build_ball_track
    from theia.settings import Settings

    s = Settings()
    truth, unsure = reference()
    rows = []
    for label, tag, mode, thr in configs():
        for v in videos():
            if proposals(tag.replace(">", "+").split("+")[0], v, thr) is None or (mode == "30" and v not in FULL_RATE):
                continue
            # "" = the model's own candidates, "t_" = what the pipeline's ball tracker makes of them
            clip_in = pipeline_input(tag, v, thr, mode)
            found = {}
            if "+" not in tag:  # pooled candidates have several rows per frame: only the tracked result counts
                at = pd.concat([c for _, c in clip_in])
                found[""] = dict(zip(at.frame.astype(int), at[["x", "y"]].to_numpy()))
            found["t_"] = {}
            for (a, b), c in clip_in:
                track = build_ball_track(c, a, b, 1080, FPS, s)
                found["t_"].update({a + i: p for i, p in enumerate(track) if np.isfinite(p[0])})
            row = dict(config=label, video=v, split=C.split_of(v), view=C.VIEW[v],
                       visible=sum((v, f) in truth for f in judged_frames(v)))
            for prefix, at in found.items():
                hit = false = 0
                for f in judged_frames(v):
                    p, t = at.get(f), truth.get((v, f))
                    if p is None or any(u[0] == v and u[1] == f and np.hypot(p[0] - u[2], p[1] - u[3]) <= 25
                                        for u in unsure):
                        continue
                    ok = t is not None and np.hypot(*(p - t)) <= 25
                    hit += ok
                    false += not ok
                row.update({f"{prefix}hit": hit, f"{prefix}false": false})
            rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    C.prepare()
    if sys.argv[1] == "sheets":
        sheets()
    else:
        run(sys.argv[2])
