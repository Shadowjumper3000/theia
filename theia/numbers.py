"""Jersey numbers per player slot, read after identity is known.

Reading during detection sees each tracker fragment for a few seconds, from whatever angle.
Here every slot's whole set is available, so we pick its best views (big, sharp, not
overlapped by another player), fuse a few consecutive frames of each view to cut blur and
noise, read them with PARSeq, and vote. If the game lists each team's shirt numbers, reads
are snapped to that roster (e.g. a stray '1' next to a real '10' can't win).
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .jersey import JerseyReader, legible, torso

CROP = (96, 96)  # fused chest crops are resized to this before stacking


def _isolated(rows: pd.DataFrame, all_boxes: pd.DataFrame) -> pd.Series:
    """True where no other person's box overlaps this one by more than 10%."""
    m = rows.reset_index().merge(all_boxes, on="frame", suffixes=("", "_o"))
    own = m.raw_track_id if "raw_track_id" in m else m.track_id  # player rows carry split ids, detections raw ones
    m = m[own != m.track_id_o]
    iw = (np.minimum(m.x2, m.x2_o) - np.maximum(m.x1, m.x1_o)).clip(lower=0)
    ih = (np.minimum(m.y2, m.y2_o) - np.maximum(m.y1, m.y1_o)).clip(lower=0)
    ov = (iw * ih / ((m.x2 - m.x1) * (m.y2 - m.y1))).groupby(m["index"]).max()
    return (ov.reindex(rows.index).fillna(0) < 0.1)


def pick_views(players: pd.DataFrame, detections: pd.DataFrame, per_slot: int = 12, min_h: int = 110,
               spacing: int = 45) -> pd.DataFrame:
    """Best frames per slot: large isolated boxes, spread out in time (different poses/angles)."""
    rows = players.assign(h=players.y2 - players.y1)
    rows = rows[rows.h >= min_h]
    rows = rows[_isolated(rows, detections[["frame", "track_id", "x1", "y1", "x2", "y2"]])]
    picked = []
    for slot, g in rows.sort_values("h", ascending=False).groupby("slot"):
        chosen: list[int] = []
        for r in g.itertuples():
            if all(abs(r.frame - f) >= spacing for f in chosen):
                chosen.append(r.frame)
                picked.append(r)
            if len(chosen) >= per_slot:
                break
    return pd.DataFrame(picked)


def _fused_crop(cap, frame: int, box: np.ndarray, player_rows: pd.DataFrame, k: int = 2) -> np.ndarray | None:
    """Median of the chest crop over frame-k..frame+k (box interpolated from neighbours):
    random noise and compression artefacts cancel, the printed number stays."""
    crops = []
    for f in range(frame - k, frame + k + 1):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read()
        if not ok:
            continue
        near = player_rows.iloc[(player_rows.frame - f).abs().argsort()[:1]]
        b = near[["x1", "y1", "x2", "y2"]].to_numpy()[0] if len(near) else box
        c = torso(img, b)
        if c.size and legible(c, min_h=20):
            crops.append(cv2.resize(c, CROP, interpolation=cv2.INTER_CUBIC))
    if not crops:
        return None
    return np.median(np.stack(crops), axis=0).astype(np.uint8)


def read_numbers(video: str | Path, players: pd.DataFrame, detections: pd.DataFrame,
                 roster: dict[str, list[int]] | None = None, backend: str = "parseq") -> pd.DataFrame:
    """Returns slot, team, number, votes, share, reads (one row per slot with any reading)."""
    reader = JerseyReader(backend)
    views = pick_views(players, detections)
    cap = cv2.VideoCapture(str(video))
    votes: dict[str, dict[int, float]] = defaultdict(lambda: defaultdict(float))
    team_of = {}
    by_slot = {s: g for s, g in players.groupby("slot")}
    for v in views.itertuples():
        team_of[v.slot] = v.team
        fused = _fused_crop(cap, int(v.frame), np.array([v.x1, v.y1, v.x2, v.y2]), by_slot[v.slot])
        if fused is None:
            continue
        for num, conf in reader.read_crop(fused):
            valid = roster.get(v.team) if roster else None
            if valid and num not in valid:
                continue  # not a shirt number on this team
            votes[v.slot][num] += conf
    cap.release()
    out = []
    for slot, vs in votes.items():
        total = sum(vs.values())
        num, best = max(vs.items(), key=lambda kv: kv[1])
        out.append({"slot": slot, "team": team_of[slot], "number": num, "votes": round(best, 2),
                    "share": round(best / total, 2), "reads": dict(vs)})
    return pd.DataFrame(out, columns=["slot", "team", "number", "votes", "share", "reads"])
