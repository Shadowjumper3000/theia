"""Kalman filter + RTS smoother for player court positions.

Each player's raw court position comes from projecting the bottom-centre of a
detection box through the homography (Court.to_court). Box-bottom jitter, jumps
(feet lifted off the floor, which projects the player further away), and far-side
pixels (1 px is roughly 15 cm of depth there) all show up as jitter or spikes in
the raw court trajectory. This offline smoother fits a constant-velocity model per
player, gates outliers, skips measurements while a player is airborne, and bridges
short gaps in detection.
"""
from __future__ import annotations


import numpy as np
import pandas as pd

from .court import Court
from .settings import Settings

_GATE = 13.8  # chi2 threshold, 2 dof
_FLOOR_STD_M = 0.02  # measurement noise floor so R is never singular

_OUT_COLUMNS = ["frame", "player_id", "sx", "sy", "vx", "vy", "airborne", "interpolated"]


def smooth_tracks(players: pd.DataFrame, court: Court, fps: float, s: Settings) -> pd.DataFrame:
    """Smooth each player's court track with a per-player CV Kalman filter + RTS pass.

    Splits each player into segments wherever consecutive input frames are further
    apart than s.smooth_max_gap_s; within a segment, missing frames are bridged
    (interpolated=True) but nothing is emitted between segments.
    """
    if players.empty:
        return pd.DataFrame(columns=_OUT_COLUMNS)

    df = _dedupe(players)
    dt = 1.0 / fps
    max_gap = s.smooth_max_gap_s * fps

    segments = []
    for pid, g in df.groupby("player_id"):
        g = g.sort_values("frame").reset_index(drop=True)
        segments.extend((pid, seg) for seg in _split_segments(g, max_gap))

    if not segments:
        return pd.DataFrame(columns=_OUT_COLUMNS)
    out = [_smooth_segment(seg, pid, court, dt, fps, s) for pid, seg in segments]
    return pd.concat(out, ignore_index=True)[_OUT_COLUMNS]


def _dedupe(players: pd.DataFrame) -> pd.DataFrame:
    """Occasionally a (player_id, frame) has >1 row; keep the tallest box."""
    df = players.assign(_h=players.y2 - players.y1)
    df = df.sort_values("_h", ascending=False).drop_duplicates(["player_id", "frame"], keep="first")
    return df.drop(columns="_h")


def _split_segments(g: pd.DataFrame, max_gap: float) -> list[pd.DataFrame]:
    frames = g.frame.values
    splits = np.where(np.diff(frames) > max_gap)[0] + 1
    return [g.iloc[idx] for idx in np.split(np.arange(len(g)), splits)]


def _airborne_flags(raw: pd.DataFrame, fps: float, s: Settings) -> np.ndarray:
    """A jump is a round trip: the foot pixel rises well above the floor level seen both
    shortly before AND shortly after, then comes back. Walking away from the camera also
    raises the foot pixel, but one-way, so it never has a lower floor level on both sides.
    (Box height is deliberately not used: raised arms grow the box without a jump.)"""
    y2 = raw.y2.to_numpy()
    frame = raw.frame.to_numpy()
    box_h = (raw.y2 - raw.y1).to_numpy()
    before, after = 0.4 * fps, 0.6 * fps
    airborne = np.zeros(len(raw), dtype=bool)
    for i in range(len(raw)):
        pre = y2[(frame >= frame[i] - before) & (frame < frame[i])]
        post = y2[(frame > frame[i]) & (frame <= frame[i] + after)]
        if len(pre) and len(post):  # largest y = lowest on screen = feet on the floor
            airborne[i] = y2[i] < min(pre.max(), post.max()) - s.jump_rise_frac * box_h[i]
    return airborne


def _measurement_cov(court: Court, u: float, v: float, box_w: float, box_h: float, s: Settings) -> np.ndarray:
    """R = J Sigma J^T: pixel-space foot noise pushed through the local homography slope."""
    eps = 1.0
    p = court.to_court(np.array([[u + eps, v], [u - eps, v], [u, v + eps], [u, v - eps]]))
    d_du = (p[0] - p[1]) / (2 * eps)
    d_dv = (p[2] - p[3]) / (2 * eps)
    J = np.column_stack([d_du, d_dv])
    sigma = np.diag([(s.foot_sigma_u * box_w) ** 2, (s.foot_sigma_v * box_h) ** 2])
    R = J @ sigma @ J.T
    R[0, 0] += _FLOOR_STD_M ** 2
    R[1, 1] += _FLOOR_STD_M ** 2
    return R


def _smooth_segment(raw: pd.DataFrame, pid: str, court: Court, dt: float, fps: float, s: Settings) -> pd.DataFrame:
    raw = raw.reset_index(drop=True)
    airborne_meas = _airborne_flags(raw, fps, s)
    by_frame = {int(f): i for i, f in enumerate(raw.frame.to_numpy())}
    frames_full = np.arange(int(raw.frame.min()), int(raw.frame.max()) + 1)
    n = len(frames_full)

    F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]])
    H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]])
    I4 = np.eye(4)
    q = s.smooth_accel_mps2 ** 2  # white-acceleration process noise, standard discrete CV Q
    q_block = q * np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]])
    Q = np.zeros((4, 4))
    Q[np.ix_([0, 2], [0, 2])] = q_block
    Q[np.ix_([1, 3], [1, 3])] = q_block

    predicted_x = np.zeros((n, 4))
    predicted_P = np.zeros((n, 4, 4))
    filtered_x = np.zeros((n, 4))
    filtered_P = np.zeros((n, 4, 4))
    accepted = np.zeros(n, dtype=bool)
    airborne_out = np.zeros(n, dtype=bool)

    x = P = None
    rejects = 0
    m = s.play_area_margin_m
    for i, f in enumerate(frames_full):
        ridx = by_frame.get(int(f))
        if i == 0:
            row = raw.iloc[ridx]  # a segment always starts on a real measurement
            x = np.array([row.cx, row.cy, 0.0, 0.0])
            P = np.diag([1.0, 1.0, 4.0, 4.0])  # generous initial covariance
            predicted_x[i], predicted_P[i] = x, P
            filtered_x[i], filtered_P[i] = x, P
            accepted[i] = True
            continue

        x_pred = F @ x
        P_pred = F @ P @ F.T + Q
        predicted_x[i], predicted_P[i] = x_pred, P_pred
        x, P = x_pred, P_pred

        if ridx is not None:
            row = raw.iloc[ridx]
            airborne_out[i] = bool(airborne_meas[ridx])
            if not airborne_out[i] and not bool(getattr(row, "hidden_feet", False)):  # hidden feet: position untrusted
                box_w = row.x2 - row.x1
                box_h = row.y2 - row.y1
                u = (row.x1 + row.x2) / 2
                v = row.y2
                R = _measurement_cov(court, u, v, box_w, box_h, s)
                z = np.array([row.cx, row.cy])
                innov = z - H @ x_pred
                Sc = H @ P_pred @ H.T + R
                d2 = float(innov @ np.linalg.solve(Sc, innov))
                plausible = -m <= row.cx <= 18 + m and -m <= row.cy <= 9 + m
                if plausible and d2 <= _GATE:
                    K = P_pred @ H.T @ np.linalg.inv(Sc)
                    x = x_pred + K @ innov
                    P = (I4 - K @ H) @ P_pred
                    accepted[i] = True
                    rejects = 0
                elif plausible:
                    rejects += 1
                    if rejects >= 8:  # the filter lost the player (or the lane switched person): restart here
                        x = np.array([row.cx, row.cy, 0.0, 0.0])
                        P = np.diag([1.0, 1.0, 4.0, 4.0])
                        accepted[i] = True
                        rejects = 0

        filtered_x[i], filtered_P[i] = x, P

    smoothed_x = filtered_x.copy()
    smoothed_P = filtered_P.copy()
    for i in range(n - 2, -1, -1):
        P_pred_next = predicted_P[i + 1]
        C = filtered_P[i] @ F.T @ np.linalg.inv(P_pred_next)
        smoothed_x[i] = filtered_x[i] + C @ (smoothed_x[i + 1] - predicted_x[i + 1])
        smoothed_P[i] = filtered_P[i] + C @ (smoothed_P[i + 1] - P_pred_next) @ C.T

    speed = np.hypot(smoothed_x[:, 2], smoothed_x[:, 3])
    scale = np.minimum(1.0, s.max_speed_mps / np.maximum(speed, 1e-9))

    return pd.DataFrame({
        "frame": frames_full,
        "player_id": pid,
        "sx": smoothed_x[:, 0],
        "sy": smoothed_x[:, 1],
        "vx": smoothed_x[:, 2] * scale,
        "vy": smoothed_x[:, 3] * scale,
        "airborne": airborne_out,
        "interpolated": ~accepted,
    })
