"""Touch / action / team classifier trained on labelled touch candidates.

Each candidate is seen as five images: a full-court thumbnail at the contact moment (who is
where) and four crops around the ball at -0.33, -0.13, 0 and +0.2 s (the motion of the
touch). A pretrained ImageNet network (frozen) turns each image into a feature vector; a
small classifier on the concatenated features predicts
  action: no-touch / serve / reception / set / attack / block / dig / free-ball
  team:   A (near the camera) / B (far), for touches.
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


def _matrix(df: pd.DataFrame) -> np.ndarray:
    return np.stack(df.x.to_list())


def train(df: pd.DataFrame):
    """Returns (action model, team model), scikit-learn pipelines."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    d = df[df.label.isin(ACTIONS)]
    action = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.05, class_weight="balanced"))
    action.fit(_matrix(d), d.label)
    t = d[(d.label != "no-touch") & d.team.isin(["A", "B"])]
    team = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.05, class_weight="balanced"))
    team.fit(_matrix(t), t.team)
    return action, team


def predict(models, df: pd.DataFrame) -> pd.DataFrame:
    action, team = models
    X = _matrix(df)
    pa = action.predict_proba(X)
    out = df[["frame"]].copy()
    out["action"] = action.classes_[pa.argmax(1)]
    out["action_p"] = pa.max(1)
    out["p_touch"] = 1 - pa[:, list(action.classes_).index("no-touch")]
    pt = team.predict_proba(X)
    out["team"] = team.classes_[pt.argmax(1)]
    out["team_p"] = pt.max(1)
    out["p_a"] = pt[:, list(team.classes_).index("A")]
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
_START = {"serve": 1.0, "reception": 0.2, "dig": 0.1}  # a sequence may begin after a missed serve


def decode_rally(probs: np.ndarray, p_a: np.ndarray, floor: float = 1e-3) -> tuple[list[str], list[str]]:
    """Viterbi over one rally's touches, deciding action and team together. probs: (n,
    len(TOUCHES)) classifier probabilities (renormalised over touch classes); p_a: (n,)
    probability that each touch is team A's. Team is part of the state because the
    grammar hinges on "same team as the previous touch?", and one hard team error would
    otherwise derail the whole rally."""
    n = len(p_a)
    if n == 0:
        return [], []
    states = [(a, t) for t in "AB" for a in TOUCHES]
    pa = np.clip(np.asarray(p_a, float), floor, 1 - floor)
    logp = np.log(np.clip(probs, floor, 1))
    emit = np.concatenate([logp + np.log(pa)[:, None], logp + np.log(1 - pa)[:, None]], axis=1)
    trans = np.array([[np.log(_GRAMMAR.get((a, b, ta == tb), floor)) for b, tb in states] for a, ta in states])
    score = np.array([np.log(_START.get(a, floor)) for a, _ in states]) + emit[0]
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


def decode_touches(pred: pd.DataFrame, action_model, X: np.ndarray, fps: float, gap_s: float = 4.0,
                   touch_threshold: float = 0.5) -> pd.DataFrame:
    """Keep likely touches, split them into rallies at gaps, decode each with the grammar
    (adds `decoded` action and `decoded_team`)."""
    classes = list(action_model.classes_)
    proba = action_model.predict_proba(X)
    keep = pred.p_touch.to_numpy() >= touch_threshold
    t = pred[keep].copy()
    pt = proba[keep][:, [classes.index(a) if a in classes else 0 for a in TOUCHES]]
    pt = pt / pt.sum(1, keepdims=True).clip(1e-9)
    t["rally_seq"] = (t.frame.diff().fillna(0) > gap_s * fps).cumsum()
    t["decoded"] = ""
    t["decoded_team"] = ""
    for _, idx in t.groupby("rally_seq").indices.items():
        acts, teams = decode_rally(pt[idx], t.p_a.iloc[idx].to_numpy())
        t.iloc[idx, t.columns.get_loc("decoded")] = acts
        t.iloc[idx, t.columns.get_loc("decoded_team")] = teams
    return t
