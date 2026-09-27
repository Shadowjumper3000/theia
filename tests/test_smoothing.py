"""Synthetic-track checks for the Kalman/RTS player-position smoother.

No video needed: we fabricate detection boxes by projecting known court
positions through a Court homography (optionally perturbed), then check that
smoothing recovers the truth better than the raw per-frame projection.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from theia.court import Court
from theia.settings import Settings
from theia.smoothing import smooth_tracks

FPS = 30.0
BOX_W, BOX_H = 50.0, 120.0

# a perspective-ish quad, like a camera behind side A's endline
COURT = Court.from_points(
    [(300, 900), (1620, 900), (1250, 300), (670, 300)],
    [(0, 0), (0, 9), (18, 9), (18, 0)],
)


def build_df(frames, true_xy, player_id="A#1", box_w=BOX_W, box_h=BOX_H, noise_std=0.0, rng=None):
    """Project true court points to a foot pixel, add pixel noise, build a box around it."""
    rows = []
    for f, (x, y) in zip(frames, true_xy):
        u, v = COURT.to_image(np.array([[x, y]]))[0]
        if noise_std:
            u += rng.normal(0, noise_std)
            v += rng.normal(0, noise_std)
        x1, x2 = u - box_w / 2, u + box_w / 2
        y1, y2 = v - box_h, v
        cx, cy = COURT.to_court(np.array([[(x1 + x2) / 2, y2]]))[0]
        rows.append(dict(frame=f, player_id=player_id, x1=x1, y1=y1, x2=x2, y2=y2, cx=cx, cy=cy))
    return pd.DataFrame(rows)


def shift_up(df: pd.DataFrame, mask, dy: float) -> pd.DataFrame:
    """Move the whole box up by dy px (feet lifted off the floor) and recompute cx, cy."""
    df = df.copy()
    df.loc[mask, "y1"] -= dy
    df.loc[mask, "y2"] -= dy
    foot = np.stack([(df.loc[mask, "x1"] + df.loc[mask, "x2"]) / 2, df.loc[mask, "y2"]], axis=1)
    cxy = COURT.to_court(foot)
    df.loc[mask, "cx"] = cxy[:, 0]
    df.loc[mask, "cy"] = cxy[:, 1]
    return df


def test_walking_player_smoothing_beats_raw():
    rng = np.random.default_rng(0)
    n = int(5 * FPS)
    frames = np.arange(n)
    v = 1.5
    # walk sideways at fixed depth (x=9) so the foot pixel doesn't drift with perspective
    # foreshortening, which would otherwise fool the airborne heuristic used below
    true_xy = np.stack([np.full(n, 9.0), 1.0 + v * frames / FPS], axis=1)
    df = build_df(frames, true_xy, noise_std=3.0, rng=rng)

    res = smooth_tracks(df, COURT, FPS, Settings())
    res = res.sort_values("frame").reset_index(drop=True)
    assert list(res.frame) == list(frames)

    raw_err = np.hypot(df.cx.values - true_xy[:, 0], df.cy.values - true_xy[:, 1])
    smooth_err = np.hypot(res.sx.values - true_xy[:, 0], res.sy.values - true_xy[:, 1])
    raw_rmse = np.sqrt(np.mean(raw_err ** 2))
    smooth_rmse = np.sqrt(np.mean(smooth_err ** 2))
    assert smooth_rmse < 0.6 * raw_rmse


def test_jump_is_flagged_airborne_and_position_held():
    n = 90
    frames = np.arange(n)
    truth = np.array([5.0, 4.0])
    true_xy = np.tile(truth, (n, 1))
    df = build_df(frames, true_xy)

    jump_frames = list(range(40, 52))
    df = shift_up(df, df.frame.isin(jump_frames), 40.0)

    raw_err = np.hypot(df.cx.values - truth[0], df.cy.values - truth[1])
    assert raw_err[jump_frames].max() > 0.5  # the raw projection is pulled off by the jump

    res = smooth_tracks(df, COURT, FPS, Settings()).set_index("frame")
    smooth_err = np.hypot(res.sx - truth[0], res.sy - truth[1])
    assert smooth_err.loc[jump_frames].max() < 0.25
    assert res.airborne.loc[jump_frames].all()


def test_gap_bridged_within_segment_and_split_beyond_max_gap():
    n = 100
    frames = np.arange(n)
    truth = np.array([5.0, 4.0])
    df = build_df(frames, np.tile(truth, (n, 1)))
    dropped = list(range(40, 60))  # 20 frames = 0.67 s, well under smooth_max_gap_s (3 s)
    df = df[~df.frame.isin(dropped)]

    res = smooth_tracks(df, COURT, FPS, Settings()).set_index("frame")
    assert set(res.index) == set(frames)  # gap bridged, one row per frame
    assert res.interpolated.loc[dropped].all()
    kept = [f for f in frames if f not in dropped]
    assert not res.interpolated.loc[kept].any()
    gap_err = np.hypot(res.sx.loc[dropped] - truth[0], res.sy.loc[dropped] - truth[1])
    assert gap_err.max() < 0.05

    # a 5 s gap must split into separate segments, with no rows emitted in between
    s = Settings()
    big_gap = int(5 * FPS)
    frames2 = np.concatenate([np.arange(10), np.arange(10 + big_gap, 20 + big_gap)])
    df2 = build_df(frames2, np.tile(truth, (len(frames2), 1)))
    res2 = smooth_tracks(df2, COURT, FPS, s)
    assert res2.frame.max() - res2.frame.min() + 1 > len(res2)  # not fully bridged
    inside = res2.frame[(res2.frame > 9) & (res2.frame < 10 + big_gap)]
    assert inside.empty


def test_outlier_measurement_is_rejected():
    n = 60
    frames = np.arange(n)
    truth = np.array([5.0, 4.0])
    df = build_df(frames, np.tile(truth, (n, 1)))
    outlier_frame = 30
    df.loc[df.frame == outlier_frame, "cx"] += 5.0

    res = smooth_tracks(df, COURT, FPS, Settings()).set_index("frame")
    err = np.hypot(res.sx.loc[outlier_frame] - truth[0], res.sy.loc[outlier_frame] - truth[1])
    assert err < 0.3


def test_walking_away_from_camera_is_not_a_jump():
    """Perspective raises the foot pixel when walking away; that must not look like a jump."""
    from theia.smoothing import _airborne_flags

    court = COURT
    xs = np.linspace(1.0, 8.5, 150)  # 5 s straight towards the net at 1.5 m/s
    foot = court.to_image(np.stack([xs, np.full_like(xs, 4.5)], axis=1))
    raw = pd.DataFrame({"frame": np.arange(150), "y2": foot[:, 1], "y1": foot[:, 1] - 120.0})
    assert not _airborne_flags(raw, 30.0, Settings()).any()
