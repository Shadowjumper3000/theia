"""Pick one consistent ball trajectory out of noisy per-frame candidates."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .settings import Settings


def build_ball_track(balls: pd.DataFrame, start: int, end: int, frame_h: int, fps: float, s: Settings) -> np.ndarray:
    """Returns an (end-start, 2) array of image positions, NaN where the ball is unknown."""
    balls = drop_static_candidates(balls, frame_h, fps, s)
    n = end - start
    pos = np.full((n, 2), np.nan)
    by_frame = {f: g[["x", "y", "conf"]].to_numpy() for f, g in balls.groupby("frame")}
    max_gap = max(1, int(round(s.ball_max_gap_s * fps)))

    last = None
    last_i = -1
    vel = np.zeros(2)
    for i in range(n):
        cands = by_frame.get(start + i)
        if cands is None:
            if last is not None and i - last_i > max_gap:
                last = None
            continue
        pick = None
        tracked = False
        if last is not None:
            gap = i - last_i
            pred = last + vel * gap
            d = np.linalg.norm(cands[:, :2] - pred, axis=1)
            j = int(np.argmin(d))
            if d[j] <= s.ball_gate * frame_h * gap:
                pick = cands[j, :2]
                tracked = True
        if pick is None:
            best = cands[np.argmax(cands[:, 2])]
            if best[2] >= s.ball_acquire_conf:
                pick = best[:2]
                vel = np.zeros(2)  # (re)acquired: no motion history yet
        if pick is None:
            continue
        if tracked:
            vel = (pick - last) / (i - last_i)
        pos[i] = pick
        last, last_i = pick, i

    pos = _drop_short_runs(pos, min_len=3)
    pos = _interpolate_gaps(pos, max_gap)
    return _smooth(pos, window=3)


def drop_static_candidates(balls: pd.DataFrame, frame_h: int, fps: float, s: Settings) -> pd.DataFrame:
    """Remove detections that keep firing at one spot (floor-line crossings, lamps, a
    ball lying by the bench). A ball in play never stays put for seconds."""
    if balls.empty:
        return balls
    cell = max(4.0, s.static_cell_frac * frame_h)
    win = balls.frame // max(1, int(s.static_window_s * fps))
    frames_in_win = balls.groupby(win).frame.nunique()
    static = np.zeros(len(balls), dtype=bool)
    for off in (0.0, 0.5):  # two staggered grids so a cluster on a cell border is still caught
        cx = ((balls.x / cell) + off).astype(int)
        cy = ((balls.y / cell) + off).astype(int)
        hits = balls.groupby([win, cx, cy]).frame.transform("nunique")
        static |= (hits >= s.static_min_share * win.map(frames_in_win)).to_numpy() & (hits >= 10).to_numpy()
    return balls[~static]


def _runs(valid: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) of consecutive True runs."""
    d = np.diff(np.concatenate([[0], valid.astype(int), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def _drop_short_runs(pos: np.ndarray, min_len: int) -> np.ndarray:
    pos = pos.copy()
    for a, b in _runs(~np.isnan(pos[:, 0])):
        if b - a < min_len:
            pos[a:b] = np.nan
    return pos


def _interpolate_gaps(pos: np.ndarray, max_gap: int) -> np.ndarray:
    pos = pos.copy()
    valid = ~np.isnan(pos[:, 0])
    for a, b in _runs(~valid):
        if a > 0 and b < len(pos) and b - a <= max_gap:
            t = np.linspace(0, 1, b - a + 2)[1:-1, None]
            pos[a:b] = pos[a - 1] + t * (pos[b] - pos[a - 1])
    return pos


def _smooth(pos: np.ndarray, window: int) -> np.ndarray:
    out = pos.copy()
    k = np.ones(window) / window
    for a, b in _runs(~np.isnan(pos[:, 0])):
        if b - a >= window:
            for c in range(2):
                sm = np.convolve(pos[a:b, c], k, mode="same")
                h = window // 2
                out[a + h: b - h, c] = sm[h: len(sm) - h]  # leave edges raw
    return out
