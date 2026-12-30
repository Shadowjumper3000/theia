"""Touch / action / team classifier trained on labelled touch candidates.

Each candidate is seen as five images: a full-court thumbnail at the contact moment (who is
where) and four crops around the ball at -0.33, -0.13, 0 and +0.2 s (the motion of the
touch). A pretrained ImageNet network (frozen) turns each image into a feature vector. A
second view is the ball's trajectory around the touch. Classifiers on both predict
  action: no-touch / serve / reception / set / attack / block / dig / free-ball
  team:   A (near the camera) / B (far), for touches.
A rally grammar then decodes action and team together, and the serve sequence gives each
rally's winner. Everything works from the ball alone: no calibration, no player detection.
With a court calibration the side of the net is a second, position-independent cue for the team (courtside.py).
Training images are cut straight from the labelling contact sheets (labelsheets.py), so no
video has to be decoded again.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .labelsheets import CELL_H, CELL_W, OFFSETS_S, ROWS, THUMB_W

ACTIONS = ["no-touch", "serve", "reception", "set", "attack", "block", "dig", "free-ball"]
SEP = 6  # white separator between sheet rows


def sheet_cells(sheet: np.ndarray, row: int) -> list[np.ndarray]:
    """Cut one candidate row (1-based) of a contact sheet into [thumbnail, crop x4]."""
    y0 = (row - 1) * (CELL_H + SEP)
    r = sheet[y0:y0 + CELL_H]
    cells = [r[:, :THUMB_W]]
    cells += [r[:, THUMB_W + k * CELL_W: THUMB_W + (k + 1) * CELL_W] for k in range(len(OFFSETS_S))]
    return cells


class Featurizer:
    """Frozen MobileNetV3 features per image (576-d), concatenated over the five images."""

    def __init__(self):
        import torch
        from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

        from .paths import models_root

        torch.hub.set_dir(str(models_root() / "torch"))
        self.torch = torch
        net = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
        self.net = torch.nn.Sequential(net.features, torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten()).eval()
        self.mean = np.array([0.485, 0.456, 0.406], np.float32)
        self.std = np.array([0.229, 0.224, 0.225], np.float32)

    def __call__(self, cells: list[np.ndarray]) -> np.ndarray:
        x = np.stack([(cv2.cvtColor(cv2.resize(c, (224, 160)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255 - self.mean)
                      / self.std for c in cells]).transpose(0, 3, 1, 2)
        with self.torch.inference_mode():
            f = self.net(self.torch.from_numpy(x)).numpy()
        return f.reshape(-1)


def build_features(sheet_dir: Path, labels: pd.DataFrame | None = None, feat: Featurizer | None = None) -> pd.DataFrame:
    """Features for every candidate on a set's sheets (joined with labels by frame if given)."""
    feat = feat or Featurizer()
    idx = pd.read_csv(sheet_dir / "index.csv")
    rows = []
    for sheet_no, g in idx.groupby("sheet"):
        img = cv2.imread(str(sheet_dir / f"sheet_{int(sheet_no):04d}.jpg"))
        for r in g.itertuples():
            rows.append((int(r.frame), feat(sheet_cells(img, int(r.row)))))
    df = pd.DataFrame({"frame": [f for f, _ in rows]})
    X = np.stack([v for _, v in rows])
    df["x"] = list(X)
    if labels is not None:
        df = df.merge(labels[["frame", "label", "team"]], on="frame", how="left")
    return df


# ---------------------------------------------------------------- ball trajectory

TRAJ_OFFSETS_S = (-1.0, -0.6, -0.4, -0.25, -0.13, -0.06, 0.0, 0.06, 0.13, 0.25, 0.4, 0.6, 1.0)


def trajectory_features(candidates: pd.DataFrame, balls: pd.DataFrame, meta: dict) -> np.ndarray:
    """Per candidate: where the ball is (relative to the contact, in frame units) around the
    touch, which offsets saw no ball, and the candidate's own position, kind, speed change and
    spacing to its neighbours. A serve, a set and an attack leave very different flights."""
    fps, W, H = meta["fps"], meta["width"], meta["height"]
    b = balls.groupby("frame")[["x", "y"]].first()
    n = int(max(b.index.max(), candidates.frame.max())) + int(2 * fps)
    xy = np.full((n, 2), np.nan)
    xy[b.index.to_numpy()] = b[["x", "y"]].to_numpy() / [W, H]
    # 5-frame NaN-mean, so one missed detection does not blank an offset
    ok = np.isfinite(xy[:, 0]).astype(float)
    k = np.ones(5)
    cnt = np.convolve(ok, k, "same")
    mean = np.stack([np.convolve(np.nan_to_num(xy[:, j]), k, "same") for j in (0, 1)], 1) / np.maximum(cnt, 1)[:, None]
    mean[cnt == 0] = np.nan

    fr = candidates.frame.to_numpy()
    c = np.array([_xy(v) for v in candidates.image_xy]) / [W, H]
    idx = np.clip(np.round(fr[:, None] + np.array(TRAJ_OFFSETS_S)[None] * fps).astype(int), 0, n - 1)
    rel = mean[idx] - c[:, None, :]
    miss = np.isnan(rel).any(2).astype(float)
    gap = np.diff(fr) / fps
    prev = np.minimum(np.r_[30.0, gap], 30)
    nxt = np.minimum(np.r_[gap, 30.0], 30)
    extra = np.column_stack([c, np.log1p(candidates.dv.to_numpy()), (candidates.kind == "floor").to_numpy(),
                             prev / 30, nxt / 30, np.log1p(prev), np.log1p(nxt)])
    return np.hstack([np.nan_to_num(rel).reshape(len(fr), -1), miss, extra]).astype(np.float32)


def _xy(v) -> tuple[float, float]:
    x, y = (float(t) for t in str(v).strip("()").split(","))
    return x, y


# ---------------------------------------------------------------- model

SURE = 0.6  # a view counts as having an opinion above this; two sure views that differ are a real disagreement


def prior_adjust(p: np.ndarray, iters: int = 100, strength: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Class-prior correction by EM (Saerens et al. 2002). The model was fitted with equal class weights
    (prior 1/K each); estimate the real class mix of the unlabelled candidates and re-weight to it."""
    k = p.shape[1]
    train, prior = np.full(k, 1 / k), np.full(k, 1 / k)
    for _ in range(iters):
        q = p * (prior / train)
        q /= q.sum(1, keepdims=True)
        new = q.mean(0)
        done = np.abs(new - prior).max() < 1e-5
        prior = new
        if done:
            break
    q = p * (prior / train) ** strength  # 1 = fully the candidates' own mix; less keeps recall of real touches
    return q / q.sum(1, keepdims=True), prior


class ActionModel:
    """Two views of a candidate, combined by geometric mean of their class probabilities:
    image features (frozen MobileNet, PCA, logistic regression) and the ball trajectory
    (gradient-boosted trees). Each alone gets ~62% of touch types on hand labels, together
    ~66%; the trajectory view is the one that tells a touch from a non-touch."""

    def __init__(self, n_pca: int = 256):
        self.n_pca = n_pca

    def fit(self, img: np.ndarray, traj: np.ndarray, label: np.ndarray, team: np.ndarray,
            weight: np.ndarray) -> "ActionModel":
        from sklearn.decomposition import PCA
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        self.pca = make_pipeline(StandardScaler(), PCA(min(self.n_pca, len(img) - 1), random_state=0)).fit(img)
        z = self.pca.transform(img)
        lr = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.05, class_weight="balanced"))
        hgb = lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, class_weight="balanced",
                                                     random_state=0)
        self.act_img = lr().fit(z, label, logisticregression__sample_weight=weight)
        self.act_traj = hgb().fit(traj, label, sample_weight=weight)
        t = (label != "no-touch") & np.isin(team, ["A", "B"])
        self.team_img = lr().fit(z[t], team[t], logisticregression__sample_weight=weight[t])
        self.team_traj = hgb().fit(np.hstack([traj, z[:, :32]])[t], team[t], sample_weight=weight[t])
        self.classes = list(self.act_img.classes_)
        return self

    def predict(self, frames: np.ndarray, img: np.ndarray, traj: np.ndarray, adjust: bool | float = False
                ) -> tuple[pd.DataFrame, np.ndarray]:
        """Per candidate: action, p_touch, p_a; plus the (n, len(TOUCHES)) touch-type probabilities.
        adjust=True re-weights the classes to the mix of these candidates (all of a video's, mostly non-touches):
        the model learned from a hand-labelled sample with equal class weights, which over-calls touches."""
        z = self.pca.transform(img)
        p_img, p_traj = self.act_img.predict_proba(z), self.act_traj.predict_proba(traj)
        pa = np.sqrt(p_img * p_traj)
        pa /= pa.sum(1, keepdims=True)
        if adjust:
            pa, self.prior_ = prior_adjust(pa, strength=1.0 if adjust is True else float(adjust))
        pt = np.sqrt(self.team_img.predict_proba(z) * self.team_traj.predict_proba(np.hstack([traj, z[:, :32]])))
        p_a = pt[:, list(self.team_img.classes_).index("A")] / pt.sum(1)
        names = np.array(self.classes)
        out = pd.DataFrame({"frame": frames, "action": names[pa.argmax(1)], "action_p": pa.max(1),
                            "p_touch": 1 - pa[:, self.classes.index("no-touch")], "p_a": p_a,
                            # the two views as separate opinions: where they differ, a person should look
                            "img_action": names[p_img.argmax(1)], "traj_action": names[p_traj.argmax(1)],
                            "disagree": (p_img.argmax(1) != p_traj.argmax(1)) & (p_img.max(1) >= SURE) & (p_traj.max(1) >= SURE),
                            "uncertainty": 1 - pa.max(1)})
        for i, c in enumerate(self.classes):  # every class probability, for decoders that want more than the argmax
            out[f"p_{c}"] = pa[:, i]
        touch = pa[:, [self.classes.index(a) if a in self.classes else 0 for a in TOUCHES]]
        return out, touch / touch.sum(1, keepdims=True).clip(1e-9)


# ---------------------------------------------------------------- labels

HUMAN_WEIGHT = 3.0  # a hand label counts this many AI (contact-sheet) labels: +6 pts touch type in CV


def load_labels(human_csv: Path, sheet_dir: Path) -> pd.DataFrame:
    """frame, label, team, weight: hand labels where they exist, AI sheet labels elsewhere."""
    parts = []
    if human_csv.exists():
        h = pd.read_csv(human_csv)
        h = h[h.label.isin(ACTIONS)].drop_duplicates("frame", keep="last").sort_values("frame")
        # labels of one touch (same label and team, clips overlapping) share a single hand label's weight
        t = h.time_s if "time_s" in h else h.frame / 30.0
        new = (h.label.ne(h.label.shift()) | h.team.astype(str).ne(h.team.astype(str).shift()) | (t.diff() > 0.8)).cumsum()
        h = h.assign(weight=HUMAN_WEIGHT / h.groupby(new).frame.transform("size"))
        parts.append(h[["frame", "label", "team", "weight"]].assign(human=True))
    ai = sorted(sheet_dir.glob("ai_labels*.csv"))
    if ai:
        a = pd.concat([pd.read_csv(f) for f in ai]).drop_duplicates("frame", keep="last")
        a = a[a.label.isin(ACTIONS)]
        if parts:
            a = a[~a.frame.isin(parts[0].frame)]
        parts.append(a[["frame", "label", "team"]].assign(weight=1.0, human=False))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["frame", "label", "team", "weight", "human"])


SPLIT_BLOCK_S = 60.0  # one minute of play stays in one split: neighbouring candidates look alike, so never straddle


def split_of(set_id: str, frames, fps: float) -> np.ndarray:
    """'train' (70%), 'validation' (15%) or 'test' (15%) per frame, fixed by the set and the minute it falls in.
    Validation tunes, test is looked at once; neither is ever trained on (see train_game)."""
    import zlib

    h = np.array([zlib.crc32(f"{set_id}:{int(f / fps // SPLIT_BLOCK_S)}".encode()) % 100 for f in np.asarray(frames)])
    return np.where(h < 70, "train", np.where(h < 85, "validation", "test"))


def legal_score(a: int, b: int, target: int) -> bool:
    """A finished set: first to `target` with two clear points (deuce goes on until the lead is exactly two)."""
    hi, lo = max(a, b), min(a, b)
    return hi >= target and (hi - lo == 2 if hi > target else hi - lo >= 2)


def set_target(position: int) -> int:
    """Points to win the set that is `position`-th (1-based) of its match: the fifth is played to 15."""
    return 15 if position == 5 else 25


def set_end_index(rallies: pd.DataFrame, target: int) -> int | None:
    """Position of the rally whose running score first is a finished set, else None. Rallies after it are
    not part of the set (warm-up, the next set, rallies the analysis invented): flag them, do not drop them."""
    for i, (a, b) in enumerate(zip(rallies.score_A, rallies.score_B)):
        if legal_score(int(a), int(b), target):
            return i
    return None


def rally_reasons(rallies: pd.DataFrame, position: int) -> list[list[str]]:
    """Per rally, why it needs a human look (empty list = nothing odd): outside the set, no point, or a touch
    sequence that cannot be a whole rally."""
    end = set_end_index(rallies, set_target(position))
    out = []
    for i, r in enumerate(rallies.itertuples()):
        acts = [a.split() for a in str(r.sequence).split(" > ")]
        why = []
        if end is not None and i > end:
            why.append("after the set's last point")
        if r.winner not in ("A", "B"):
            why.append("no point decided")
        if not acts or acts[0][1:] != ["serve"]:
            why.append("no serve found")
        if len(acts) > 1 and acts[0] == acts[1]:
            why.append("serve counted twice")
        if acts and acts[-1][1:] == ["set"]:
            why.append("ends on a set, the attack is missing")
        out.append(why)
    return out


# ---------------------------------------------------------------- rally grammar

TOUCHES = ["serve", "reception", "set", "attack", "block", "dig", "free-ball"]
# allowed (previous action, next action, same_team?) with a plausibility weight; a rally's
# grammar tells a dig from a reception far better than a few frames do
_GRAMMAR = {
    ("serve", "reception", False): 1.0, ("serve", "block", False): 0.02,
    ("reception", "set", True): 1.0, ("reception", "attack", True): 0.3, ("reception", "free-ball", True): 0.2,
    ("reception", "dig", False): 0.1,
    ("set", "attack", True): 1.0, ("set", "free-ball", True): 0.2, ("set", "block", False): 0.1, ("set", "dig", False): 0.2,
    ("attack", "block", False): 0.5, ("attack", "dig", False): 1.0,
    ("block", "dig", False): 0.6, ("block", "dig", True): 0.5, ("block", "set", True): 0.3, ("block", "attack", False): 0.1,
    ("dig", "set", True): 1.0, ("dig", "attack", True): 0.3, ("dig", "free-ball", True): 0.3, ("dig", "dig", False): 0.2,
    ("free-ball", "dig", False): 1.0, ("free-ball", "reception", False): 0.3,
}
# a rally opens after seconds of silence with a serve, or with the reception of a serve the
# candidates missed (far serves fly straight at the camera and barely change direction)
_START = {"serve": 1.0, "reception": 0.5, "dig": 0.01}


SERVE_HIT_S = 1.5  # serve candidates this close together are one hit


def serve_hit(serve: np.ndarray, frames: np.ndarray, p_serve: np.ndarray, fps: float
              ) -> tuple[np.ndarray, np.ndarray]:
    """One hit of a serve yields several candidates a few frames apart: keep mask over a rally's candidates that
    leaves one of them (the likeliest serve) for the first such hit. Also returns the frames to start a rally
    at: the one left over takes the hit's first, so rally start times (the key of hand fixes) do not move."""
    keep = np.ones(len(frames), dtype=bool)
    start = frames.copy()
    idx = np.flatnonzero(serve)
    if not len(idx):
        return keep, start
    later = np.flatnonzero(np.diff(frames[idx]) > SERVE_HIT_S * fps)
    hit = idx[:later[0] + 1] if len(later) else idx
    keep[hit[0]:hit[-1] + 1] = False
    # nothing comes before a serve: one or two candidates ahead of a repeated hit are the toss, not a rally
    if len(hit) > 1 and hit[0] <= 2:
        keep[:hit[0]] = False
    best = hit[p_serve[hit].argmax()]
    start[best] = frames[hit[0] if keep[:hit[0]].any() else 0]
    keep[best] = True
    return keep, start


def decode_rally(probs: np.ndarray, p_a: np.ndarray, floor: float = 1e-3,
                 serve_a: float | None = None) -> tuple[list[str], list[str]]:
    """Viterbi over one rally's touches, deciding action and team together. probs: (n,
    len(TOUCHES)) classifier probabilities (renormalised over touch classes); p_a: (n,)
    probability that each touch is team A's. Team is part of the state because the
    grammar hinges on "same team as the previous touch?", and one hard team error would
    otherwise derail the whole rally. serve_a: probability that team A served, from a cue outside the touches."""
    n = len(p_a)
    if n == 0:
        return [], []
    states = [(a, t) for t in "AB" for a in TOUCHES]
    pa = np.clip(np.asarray(p_a, float), floor, 1 - floor)
    logp = np.log(np.clip(probs, floor, 1))
    emit = np.concatenate([logp + np.log(pa)[:, None], logp + np.log(1 - pa)[:, None]], axis=1)
    trans = np.array([[np.log(_GRAMMAR.get((a, b, ta == tb), floor)) for b, tb in states] for a, ta in states])
    trans[:, [b == "serve" for b, _ in states]] = -np.inf  # a serve only opens a rally
    score = np.array([np.log(_START.get(a, floor)) for a, _ in states]) + emit[0]
    if serve_a is not None:  # a rally that opens with anything but a serve was served by the other team
        score += np.log([serve_a if (t == "A") == (a == "serve") else 1 - serve_a for a, t in states])
    back = np.zeros((n, len(states)), dtype=int)
    for i in range(1, n):
        cand = score[:, None] + trans
        back[i] = cand.argmax(0)
        score = cand.max(0) + emit[i]
    seq = [int(score.argmax())]
    for i in range(n - 1, 0, -1):
        seq.append(int(back[i][seq[-1]]))
    seq = [states[j] for j in seq[::-1]]
    return [a for a, _ in seq], [t for _, t in seq]


def keep_touches(p: np.ndarray, frames: np.ndarray, fps: float, hi: float, lo: float | None = None,
                 hys_s: float = 3.0) -> np.ndarray:
    """Touch decision with hysteresis: candidates at or above `hi` are touches; one at or above `lo` is too if a touch
    is within `hys_s` seconds (play is going on there, so the bar for the next touch is lower)."""
    keep = p >= hi
    if lo is None or lo >= hi:
        return keep
    order = np.argsort(frames)
    f = frames[order].astype(float)
    k = keep[order]
    cand = (p[order] >= lo) & ~k
    for _ in range(4):  # chains: a newly kept touch can pull in the next one
        kf = f[k]
        if not len(kf):
            break
        i = np.searchsorted(kf, f)
        near = np.minimum(np.abs(f - kf[np.clip(i, 0, len(kf) - 1)]), np.abs(f - kf[np.clip(i - 1, 0, len(kf) - 1)])) <= hys_s * fps
        add = cand & near
        if not add.any():
            break
        k = k | add
        cand = cand & ~add
    out = np.zeros_like(keep)
    out[order] = k
    return out


def decode_touches(pred: pd.DataFrame, touch_p: np.ndarray, fps: float, gap_s: float = 4.0,
                   touch_threshold: float = 0.5, lo_threshold: float | None = None, hys_s: float = 3.0,
                   serve_threshold: float | None = None, court=None) -> pd.DataFrame:
    """Keep likely touches (see keep_touches), split them into rallies at gaps, merge the candidates of the serve
    (see serve_hit) and decode each rally with the grammar (adds `decoded` action and `decoded_team`). With `court`
    (courtside.CourtSides) the side of the net replaces the model's team by as much as it is sure."""
    keep = keep_touches(pred.p_touch.to_numpy(), pred.frame.to_numpy(), fps, touch_threshold, lo_threshold, hys_s)
    if serve_threshold is not None and "p_serve" in pred:  # a likely serve opens a rally even when P(touch) is low (far serves, aces)
        keep |= pred.p_serve.to_numpy() >= serve_threshold
    t = pred[keep].copy()
    pt = touch_p[keep]
    t["rally_seq"] = (t.frame.diff().fillna(0) > gap_s * fps).cumsum()
    one, start = np.ones(len(t), dtype=bool), t.frame.to_numpy().copy()
    for idx in t.groupby("rally_seq").indices.values():
        g = t.iloc[idx]
        if "p_serve" in g:
            one[idx], start[idx] = serve_hit((g.action == "serve").to_numpy(), g.frame.to_numpy(), g.p_serve.to_numpy(), fps)
    t["start_frame"] = start
    t, pt = t[one].copy(), pt[one]
    t["decoded"] = ""
    t["decoded_team"] = ""
    if court is not None and len(t):
        side, sure = np.array([court.touch(int(f)) for f in t.frame]).T
        t["p_a"] = (1 - sure) * t.p_a.to_numpy() + sure * side
    last = -1
    for _, idx in t.groupby("rally_seq").indices.items():
        serve_a = None if court is None else court.serve(int(t.start_frame.iloc[idx[0]]), last)
        last = int(t.frame.iloc[idx[-1]])
        acts, teams = decode_rally(pt[idx], t.p_a.iloc[idx].to_numpy(), serve_a=serve_a)
        t.iloc[idx, t.columns.get_loc("decoded")] = acts
        t.iloc[idx, t.columns.get_loc("decoded_team")] = teams
    return t


MIN_DIG_RALLY_TOUCHES = 3


def rallies_from_touches(touches: pd.DataFrame, fps: float, points: pd.DataFrame | None = None,
                         max_gap_s: float = 90.0) -> list:
    """Ball-only rallies (no calibration, no player identity: credits go to the team).
    A touch group is a rally if it opens with a serve (or a reception: the serve was missed).
    The winner is the team that serves the next rally, the one cue that survives a missed
    landing (and more reliable than a hand-pressed point key, which is easily mixed up with
    "landed on the near side"); labelled points only decide rallies with no next serve."""
    from .events import Rally, Touch, credit_rally
    from .court import other

    rallies = []
    for _, g in touches.groupby("rally_seq"):
        first, team = g.decoded.iloc[0], g.decoded_team.iloc[0]
        # a long group that opens with a dig is a rally whose serve (and reception) went undetected: the digging team received
        if first not in ("serve", "reception") and not (first == "dig" and len(g) >= MIN_DIG_RALLY_TOUCHES):
            continue
        serving = team if first == "serve" else other(team)
        ts = [Touch(int(r.frame), r.decoded_team, r.decoded_team, (float("nan"), float("nan")), r.decoded)
              for r in g.itertuples()]
        if first != "serve":
            ts.insert(0, Touch(ts[0].frame, serving, serving, ts[0].court_xy, "serve"))
        rallies.append(Rally(len(rallies) + 1, serving, ts, int(g.start_frame.iloc[0] if "start_frame" in g else g.frame.iloc[0]),
                             int(g.frame.iloc[-1]), "ball"))
    for r, nxt in zip(rallies, rallies[1:] + [None]):
        if nxt is not None and (nxt.start_frame - r.end_frame) / fps <= max_gap_s:
            r.winner = nxt.serving_team
            r.end_reason = "next serve"
        if r.winner is None and points is not None and len(points):
            hi = nxt.start_frame if nxt is not None else r.end_frame + int(max_gap_s * fps)
            p = points[(points.frame >= r.start_frame) & (points.frame < hi)]
            if len(p):
                r.winner = p.team.iloc[-1]
                r.end_reason = "labelled"
        if r.winner:
            credit_rally(r)
        else:
            r.note = "outcome unknown"
    return rallies


# ---------------------------------------------------------------- per set / per game

def read_touches_csv(path) -> pd.DataFrame:
    """ball_touches.csv. Older files carry `disagree` / `uncertainty` as *_x, *_y (merged in twice)."""
    t = pd.read_csv(path)
    return t.rename(columns={f"{c}_x": c for c in ("disagree", "uncertainty")})


def human_anchors(path) -> pd.DataFrame:
    """One row per hand-labelled touch (the anchor of each label group), sides as labelled."""
    if not path.exists():
        return pd.DataFrame(columns=["frame", "label", "team"])
    h = pd.read_csv(path)
    h["group"] = h["group"].fillna(h.frame) if "group" in h else h.frame
    return h[h.frame == h.group][["frame", "label", "team"]]


def on_far_side(frames, fps: float, far: list) -> np.ndarray:
    """True where our team plays on the far side (`far` = the set's [[from_s, to_s], ...] in game.json)."""
    t = np.asarray(frames, dtype=float) / fps
    return np.any([(t >= a) & (t < b) for a, b in far], axis=0) if far else np.zeros(len(t), dtype=bool)


def our_team_is_a(df: pd.DataFrame, col: str, fps: float, far: list) -> pd.DataFrame:
    """The models see sides (A = near the camera, B = far). Swap `col` while our team is on the far side, so that
    from here on A = our team."""
    m = on_far_side(df.frame, fps, far)
    df = df.copy()
    df.loc[m, col] = df.loc[m, col].map({"A": "B", "B": "A"}).fillna(df.loc[m, col])
    if "p_a" in df:
        df.loc[m, "p_a"] = 1 - df.loc[m, "p_a"]
    return df


def set_inputs(game, set_id: str) -> dict:
    """A set's candidates with image + trajectory features and labels. Builds the contact
    sheets and image features on first use (sheets need one pass over the video)."""
    import json

    from .labelsheets import make_sheets

    sp = game.set(set_id)
    meta = json.loads((sp.work / "meta.json").read_text())
    cands = pd.read_csv(sp.work / "candidates.csv").sort_values("frame").drop_duplicates("frame").reset_index(drop=True)
    sheets = sp.work / "labelsheets"
    feats = sp.work / "features.pkl"
    stale = not (sheets / "index.csv").exists() or set(pd.read_csv(sheets / "index.csv").frame) != set(cands.frame)
    if stale and feats.exists() and not Path(game.video_for(set_id)).exists():
        stale = False  # a set moved without its video (training data from another machine): use its features
    if stale:  # new candidates: re-cut every sheet (labels refer to frames, not sheet rows)
        print(f"[{set_id}] cutting contact sheets for {len(cands)} candidates")
        make_sheets(game.video_for(set_id), cands, meta["fps"], sheets)
        feats.unlink(missing_ok=True)
    if not feats.exists():
        build_features(sheets)[["frame", "x"]].to_pickle(feats)
    img = pd.read_pickle(feats).drop_duplicates("frame")
    cands = cands.merge(img, on="frame")
    traj = trajectory_features(cands, pd.read_csv(sp.work / "balls_vballnet.csv"), meta)
    labels = load_labels(game.root / f"{set_id}_touch_labels.csv", sheets)
    lab = cands[["frame"]].merge(labels, on="frame", how="left")
    points = pd.DataFrame(columns=["frame", "team"])
    human = game.root / f"{set_id}_touch_labels.csv"
    if human.exists():
        h = pd.read_csv(human)
        points = h[h.label == "point"][["frame", "team"]]
    return {"meta": meta, "frames": cands.frame.to_numpy(), "img": np.stack(cands.x.to_list()), "traj": traj,
            "label": lab.label.to_numpy(), "team": lab.team.to_numpy(), "weight": lab.weight.to_numpy(),
            "human": lab.human.fillna(False).to_numpy(dtype=bool), "split": split_of(set_id, cands.frame, meta["fps"]),
            "points": points, "far": game.set_config(set_id).get("far", [])}


def train_game(inputs: dict[str, dict], use_all: bool = False) -> ActionModel:
    """One model over every labelled candidate of the given sets, validation and test minutes left out
    (use_all=True refits on everything once the numbers are accepted)."""
    ok = {s: (d["label"].astype(object) == d["label"].astype(object)) & (use_all | (d.get("split", "train") == "train"))
          for s, d in inputs.items()}  # not NaN
    cat = lambda key: np.concatenate([d[key][ok[s]] for s, d in inputs.items()])
    if sum(m.sum() for m in ok.values()) == 0:
        raise SystemExit("no labelled touches yet: `theia label` a set, or add contact-sheet labels")
    return ActionModel().fit(cat("img"), cat("traj"), cat("label").astype(str), cat("team").astype(object).astype(str),
                             cat("weight").astype(float))


def evaluate(model: ActionModel, inputs: dict[str, dict]) -> dict:
    """Accuracy on hand labels in the validation and test minutes: touch type (among labelled touches) and team."""
    res = {}
    for name in ("validation", "test"):
        y, yp, t, tp = [], [], [], []
        for d in inputs.values():
            m = d["human"] & (d["split"] == name) & (d["label"].astype(object) == d["label"].astype(object))
            if not m.any():
                continue
            pred, _ = model.predict(d["frames"][m], d["img"][m], d["traj"][m])
            y += list(d["label"][m]); yp += list(pred.action)
            tm = np.array([lab != "no-touch" and tm_ in ("A", "B") for lab, tm_ in zip(d["label"][m], d["team"][m])])
            t += list(d["team"][m][tm]); tp += list(np.where(pred.p_a[tm] >= 0.5, "A", "B"))
        y, yp, t, tp = map(np.array, (y, yp, t, tp))
        touch = y != "no-touch"
        res[name] = {"labels": len(y), "action_acc": round(float((y == yp).mean()), 3) if len(y) else None,
                     "touch_type_acc": round(float((y[touch] == yp[touch]).mean()), 3) if touch.any() else None,
                     "team_acc": round(float((t == tp).mean()), 3) if len(t) else None}
    return res


def run_set(model: ActionModel, d: dict, s, court=None) -> tuple[pd.DataFrame, list]:
    """Touches (decoded) and rallies for one set; `court` (courtside.CourtSides) where the video is calibrated."""
    pred, touch_p = model.predict(d["frames"], d["img"], d["traj"], adjust=s.action_prior_strength)
    touches = decode_touches(pred, touch_p, d["meta"]["fps"], s.action_rally_gap_s, s.action_touch_threshold,
                             s.action_touch_lo, s.action_hys_s, s.action_serve_thr, court)
    fps, far, points = d["meta"]["fps"], d.get("far", []), d["points"]
    # swapped before the rallies are built: winner = next server then holds across a side change
    touches = our_team_is_a(touches, "decoded_team", fps, far)
    if len(points):
        points = our_team_is_a(points, "team", fps, far)
    return touches, rallies_from_touches(touches, fps, points)
