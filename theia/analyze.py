"""Stage 2: cached detections -> players, ball track, rallies, stats. Cheap; re-run freely while tuning."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .ball import build_ball_track
from .paths import SetPaths
from .court import Court
from .events import Contact, Rally, build_rallies, detect_contacts, find_servers
from .identity import Appearance, load_roster
from .players import build_players
from .pose import load_pose
from .settings import Settings
from .smoothing import smooth_tracks
from .stats import player_stats, rally_log, touch_log


@dataclass
class Analysis:
    meta: dict
    court: Court
    players: pd.DataFrame  # per-frame detections with identity (raw boxes; cx/cy smoothed)
    positions: pd.DataFrame  # smoothed court position per player per frame (gaps bridged)
    tracklets: pd.DataFrame  # what happened to every raw track (player / spectator / ...)
    ball: np.ndarray  # image xy per frame from meta["start"], NaN = unknown
    ball_xyz: np.ndarray  # court xyz per frame from 3-D flight fits, NaN = unknown
    whistles: list[int]  # frames
    contacts: list[Contact]
    rallies: list[Rally]
    stats: pd.DataFrame


def analyze(sp: SetPaths, court: Court, s: Settings) -> Analysis:
    """Reads the set's work/ data (and its hand-made roster); writes nothing (see save)."""
    cache = sp.work
    meta = json.loads((cache / "meta.json").read_text())
    fps, start, end, H = meta["fps"], meta["start"], meta["end"], meta["height"]
    dets = pd.read_csv(cache / "detections.csv")
    balls = pd.read_csv(cache / "balls.csv")
    if (cache / "balls_vballnet.csv").exists():  # second ball detector: merge its candidates
        balls = pd.concat([balls, pd.read_csv(cache / "balls_vballnet.csv")], ignore_index=True)
    ocr = pd.read_csv(cache / "ocr.csv")

    slot_numbers = {}
    if (cache / "numbers.csv").exists():  # per-slot readings from `theia numbers`, when confident
        n = pd.read_csv(cache / "numbers.csv")
        n = n[(n.share >= s.slot_number_min_share) & (n.votes >= s.slot_number_min_votes)]
        slot_numbers = dict(zip(n.slot, n.number.astype(int)))
    players, tracklets = build_players(dets, ocr, court, fps, s, Appearance.load(cache / "appearance.npz"),
                                       load_roster(sp.roster), slot_numbers)
    positions = smooth_tracks(players, court, fps, s) if not players.empty else pd.DataFrame(
        columns=["frame", "player_id", "sx", "sy", "vx", "vy", "airborne", "interpolated"])
    if not players.empty:  # touch locations and team side use the smoothed positions
        players = players.merge(positions[["frame", "player_id", "sx", "sy"]], on=["frame", "player_id"], how="left")
        players = players.assign(raw_cx=players.cx, raw_cy=players.cy,
                                 cx=players.sx.fillna(players.cx), cy=players.sy.fillna(players.cy)).drop(columns=["sx", "sy"])
        info = players.drop_duplicates("player_id").set_index("player_id")[["team", "number"]]
        positions = positions.join(info, on="player_id")

    ball = build_ball_track(balls, start, end, H, fps, s)
    contacts = detect_contacts(ball, start, fps, H, players, court, s, load_pose(cache / "pose.csv"))
    whistles = _whistles(meta, cache, s)
    servers = find_servers(whistles, positions, fps, s) if len(positions) else {}
    rallies = build_rallies(contacts, ball, start, fps, court, s, whistles, servers, near_team(court), H)
    ball_xyz = _ball_3d(ball, start, rallies, court, fps, s)
    return Analysis(meta, court, players, positions, tracklets, ball, ball_xyz, whistles, contacts, rallies,
                    player_stats(rallies))


def near_team(court: Court) -> str | None:
    """Which team's half the camera looks from (camera behind or near that endline), or None
    for a side-on camera. Derived from the calibration, so it follows the camera between videos."""
    try:
        from .ball3d import camera_from_court
        x = camera_from_court(court).center()[0]
    except Exception:
        return None
    if x < 4.5:
        return "A"
    if x > 13.5:
        return "B"
    return None


def _whistles(meta: dict, out_dir: Path, s: Settings) -> list[int]:
    from .audio import whistles_for_video

    fps = meta["fps"]
    try:
        events = whistles_for_video(meta["video"], meta["start"] / fps, meta["end"] / fps, s,
                                    cache=out_dir / "whistles.csv")
    except Exception as e:  # no ffmpeg / no audio track: rallies still work without whistles
        print(f"whistle detection skipped: {e}")
        return []
    return [int(round(t0 * fps)) for t0, _ in events]


def _ball_3d(ball: np.ndarray, start: int, rallies: list[Rally], court: Court, fps: float, s: Settings) -> np.ndarray:
    """Fit ballistic flights between consecutive touches of each rally."""
    from .ball3d import camera_from_court, reconstruct

    out = np.full((len(ball), 3), np.nan)
    try:
        cam = camera_from_court(court)
    except Exception as e:
        print(f"3-D ball skipped: {e}")
        return out
    for r in rallies:
        anchors = [(t.frame, (t.court_xy[0], t.court_xy[1], s.contact_height_m), 1.0) for t in r.touches]
        if r.landing_xy is not None:
            sigma = 0.2 if r.end_reason == "floor" else 1.0  # only a seen bounce is exact
            anchors.append((r.end_frame, (r.landing_xy[0], r.landing_xy[1], 0.0), sigma))
        anchors = sorted({a[0]: a for a in anchors}.values())
        if len(anchors) >= 2:
            xyz = reconstruct(ball, start, anchors, cam, fps, s)
            out = np.where(np.isnan(out), xyz, out)
    return out


def save(a: Analysis, sp: SetPaths) -> None:
    """Machine data to work/<game>/<set>/, human-facing tables to output/<game>/<set>_*."""
    work = sp.work
    fps = a.meta["fps"]
    frames = np.arange(a.meta["start"], a.meta["end"])
    ball_df = pd.DataFrame({"frame": frames, "x": a.ball[:, 0], "y": a.ball[:, 1],
                            "court_x": a.ball_xyz[:, 0], "court_y": a.ball_xyz[:, 1], "height": a.ball_xyz[:, 2]})
    rallies, touches = rally_log(a.rallies, fps), touch_log(a.rallies, fps)
    contacts = pd.DataFrame([asdict(c) for c in a.contacts])
    tracklets = a.tracklets.drop(columns=["emb", "color"], errors="ignore")

    a.players.to_csv(work / "player_tracks.csv", index=False)
    a.positions.to_csv(work / "player_positions.csv", index=False)
    tracklets.to_csv(work / "tracklets.csv")
    ball_df.to_csv(work / "ball_track.csv", index=False)
    contacts.to_csv(work / "contacts.csv", index=False)
    touches.to_csv(sp.out("touches.csv"), index=False)
    rallies.to_csv(sp.out("rallies.csv"), index=False)
    a.stats.to_csv(sp.out("stats.csv"), index=False)
    with pd.ExcelWriter(sp.out("stats.xlsx")) as xl:
        a.stats.to_excel(xl, sheet_name="players", index=False)
        rallies.to_excel(xl, sheet_name="rallies", index=False)
        touches.to_excel(xl, sheet_name="touches", index=False)


def summary(a: Analysis) -> str:
    scored = [r for r in a.rallies if r.winner]
    score = {t: sum(r.winner == t for r in scored) for t in "AB"}
    status = a.tracklets.status.value_counts().to_dict() if len(a.tracklets) else {}
    slots = a.players.groupby("team").slot.nunique().to_dict() if not a.players.empty else {}
    numbered = a.players.dropna(subset=["number"]).slot.nunique() if not a.players.empty else 0
    return "\n".join([
        f"tracklets: {status}",
        f"player slots: A {slots.get('A', 0)}, B {slots.get('B', 0)} ({numbered} with jersey numbers)",
        f"ball visible: {np.mean(~np.isnan(a.ball[:, 0])):.0%} of frames, 3-D fit on {np.mean(~np.isnan(a.ball_xyz[:, 0])):.0%}",
        f"whistles: {len(a.whistles)}  contacts: {len(a.contacts)}  rallies: {len(a.rallies)} ({len(scored)} scored)",
        f"score A {score['A']} - {score['B']} B",
    ])
