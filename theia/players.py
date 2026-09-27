"""Turn raw person tracks into on-court players: court position, team, roster slot, number."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .court import Court
from .identity import Appearance, resolve_identities
from .settings import Settings


def build_players(dets: pd.DataFrame, ocr: pd.DataFrame, court: Court, fps: float, s: Settings,
                  app: Appearance | None = None, roster: dict[str, str] | None = None
                  ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (per-frame player rows, per-tracklet decisions).

    Rows: frame, track_id, box, cx/cy (court metres of the feet), team, slot, number, player_id.
    Without appearance data (older detection runs) fragments are only joined across
    short, physically plausible gaps."""
    cols = ["cx", "cy", "team", "slot", "number", "player_id"]
    if dets.empty:
        return dets.assign(**{c: [] for c in cols}), pd.DataFrame()
    foot = np.stack([(dets.x1 + dets.x2) / 2, dets.y2], axis=1)
    cxy = court.to_court(foot)
    df = dets.assign(cx=cxy[:, 0], cy=cxy[:, 1])
    df = correct_hidden_feet(df, court, s)
    return resolve_identities(df, app, ocr, fps, s, roster)


def _bottom_hidden(df: pd.DataFrame) -> np.ndarray:
    """Box bottom lies inside a nearer person's box (whose own bottom is lower in the image)."""
    out = np.zeros(len(df), dtype=bool)
    pos = pd.Series(np.arange(len(df)), index=df.index)
    for _, g in df.groupby("frame"):
        if len(g) < 2:
            continue
        x1, y1, x2, y2 = (g[c].to_numpy() for c in ("x1", "y1", "x2", "y2"))
        w = x2 - x1
        ov = np.clip(np.minimum(x2[:, None], x2[None, :]) - np.maximum(x1[:, None], x1[None, :]), 0, None)
        hid = ((ov > 0.3 * w[:, None]) & (y2[None, :] > y2[:, None] + 5)
               & (y1[None, :] < y2[:, None]) & (y2[:, None] < y2[None, :]))
        out[pos[g.index].to_numpy()] = hid.any(axis=1)
    return out


def correct_hidden_feet(df: pd.DataFrame, court: Court, s: Settings) -> pd.DataFrame:
    """Players behind others have their legs hidden; the box then ends above the feet and the
    'foot' projects metres too far away. For boxes clearly shorter than a standing person at
    that spot whose bottom is covered by a nearer player, place them from the head instead:
    the top of the box back-projected to head height."""
    try:
        from .ball3d import camera_from_court
        cam = camera_from_court(court)
    except Exception:
        return df.assign(hidden_feet=False)
    ground = np.column_stack([df.cx, df.cy, np.zeros(len(df))])
    head = ground.copy()
    head[:, 2] = s.person_height_m
    expected_h = cam.project(ground)[:, 1] - cam.project(head)[:, 1]
    ratio = (df.y2 - df.y1).to_numpy() / np.maximum(expected_h, 1.0)
    fix = (ratio < s.hidden_feet_ratio) & _bottom_hidden(df)
    if not fix.any():
        return df.assign(hidden_feet=fix)
    from .court import _undistort

    uv = _undistort(np.column_stack([(df.x1 + df.x2).to_numpy()[fix] / 2, df.y1.to_numpy()[fix]]),
                    cam.image_size, cam.k1)
    rays = np.linalg.solve(cam.K, np.column_stack([uv, np.ones(len(uv))]).T)  # 3 x n, camera frame
    R, C = cam.Rt[:, :3], cam.center()
    world = R.T @ rays
    t = (s.person_height_m - C[2]) / np.where(np.abs(world[2]) < 1e-9, np.nan, world[2])
    xy = (C[:, None] + t * world)[:2].T
    ok = np.isfinite(xy).all(axis=1) & (t > 0)
    cx, cy = df.cx.to_numpy().copy(), df.cy.to_numpy().copy()
    idx = np.flatnonzero(fix)[ok]
    cx[idx], cy[idx] = xy[ok, 0], xy[ok, 1]
    return df.assign(cx=cx, cy=cy, hidden_feet=fix)
