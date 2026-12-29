"""Stage 3: bird's-eye court video (optionally side by side with the annotated source video)."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

from .court import COURT_LINES, LENGTH, NET_X, WIDTH

if TYPE_CHECKING:  # annotations only: render_actions must not need the player pipeline
    from .analyze import Analysis

PX = 40  # pixels per metre on the map
MARGIN = 3.0  # metres of free zone drawn around the court
TEAM_BGR = {"A": (60, 60, 230), "B": (230, 140, 40)}
BALL_BGR = (0, 230, 255)
RING_BGR = {"A": (248, 189, 56), "B": (106, 114, 244)}  # analysis view colours: cyan-blue, coral
MAP_W, MAP_H = int((LENGTH + 2 * MARGIN) * PX), int((WIDTH + 2 * MARGIN) * PX) + 50  # +50 scoreboard strip


def to_map(x: float, y: float) -> tuple[int, int]:
    return int(round((x + MARGIN) * PX)), int(round((y + MARGIN) * PX)) + 50


def court_base() -> np.ndarray:
    img = np.full((MAP_H, MAP_W, 3), (70, 110, 60), np.uint8)  # free zone
    cv2.rectangle(img, to_map(0, 0), to_map(LENGTH, WIDTH), (60, 130, 210), -1)  # playing court
    for a, b in COURT_LINES:
        cv2.line(img, to_map(*a), to_map(*b), (255, 255, 255), 2, cv2.LINE_AA)
    cv2.line(img, to_map(NET_X, -0.5), to_map(NET_X, WIDTH + 0.5), (30, 30, 30), 4)  # net
    cv2.rectangle(img, (0, 0), (MAP_W, 50), (25, 25, 25), -1)
    return img


def ball_map_estimate(a: Analysis) -> np.ndarray:
    """The airborne ball has no reliable ground position from one camera, so on the map we
    move it between known anchors: the player touching it and the spot where it lands."""
    start, n = a.meta["start"], a.meta["end"] - a.meta["start"]
    est = np.full((n, 2), np.nan)
    for r in a.rallies:
        anchors = [(t.frame, t.court_xy) for t in r.touches]
        if r.landing_xy is not None:
            anchors.append((r.end_frame, r.landing_xy))
        for (f0, p0), (f1, p1) in zip(anchors, anchors[1:]):
            if f1 <= f0:
                continue
            w = np.linspace(0, 1, f1 - f0 + 1)[:, None]
            est[f0 - start: f1 - start + 1] = np.asarray(p0) + w * (np.asarray(p1) - np.asarray(p0))
    return est


def _timeline(a: Analysis):
    """Per-frame captions and running score."""
    captions: dict[int, str] = {}
    score_at: list[tuple[int, dict]] = []
    score = {"A": 0, "B": 0}
    for r in a.rallies:
        for t in r.touches:
            captions[t.frame] = f"{t.player_id} {t.action}"
        if r.winner:
            score[r.winner] += 1
        captions[r.end_frame] = f"point {r.winner or '?'}: {r.note}"
        score_at.append((r.end_frame, dict(score)))
    return captions, score_at


def interpolated_boxes(players, max_gap: int):
    """Per-player boxes for every frame, linearly bridged over gaps up to max_gap frames
    (dead time is only sampled every few frames; detections also drop out briefly).
    Without this, boxes flash on and off."""
    import pandas as pd

    parts = []
    for pid, g in players.groupby("player_id"):
        g = g.sort_values("frame").drop_duplicates("frame").set_index("frame")
        full = np.arange(g.index.min(), g.index.max() + 1)
        r = g[["x1", "y1", "x2", "y2"]].reindex(full)
        measured = r.x1.notna()
        r = r.interpolate(limit_area="inside")
        run = (measured != measured.shift()).cumsum()  # ids of runs of measured / missing frames
        long_gap = (~measured) & (run.map(run.value_counts()) > max_gap)
        r[long_gap] = np.nan
        r = r.assign(player_id=pid, team=g.team.iloc[0], measured=measured.to_numpy()).dropna()
        parts.append(r.rename_axis("frame").reset_index())
    return pd.concat(parts, ignore_index=True) if parts else players.iloc[:0]


def _label(number, slot: str) -> str:
    if number == number and number is not None:  # not NaN
        return str(int(number))
    return slot.split("-P")[-1] if "-P" in str(slot) else "?"


def render(video: str | Path, a: Analysis, out_path: str | Path, side_by_side: bool = True) -> Path:
    start, end, fps = a.meta["start"], a.meta["end"], a.meta["fps"]
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    base = court_base()
    gap = int(1.5 * fps)
    boxes = {f: g for f, g in interpolated_boxes(a.players, gap).groupby("frame")} if not a.players.empty else {}
    dots = {f: g for f, g in a.positions.groupby("frame")} if not a.positions.empty else {}
    slot_of = a.players.drop_duplicates("player_id").set_index("player_id").slot.to_dict() if not a.players.empty else {}
    ball_est = ball_map_estimate(a)
    captions, score_at = _timeline(a)
    landings = [(r.end_frame, r.landing_xy) for r in a.rallies if r.landing_xy]

    src_h = MAP_H
    src_w = int(a.meta["width"] * src_h / a.meta["height"])
    size = (MAP_W + src_w, MAP_H) if side_by_side else (MAP_W, MAP_H)
    out_path = Path(out_path)
    raw = out_path.with_suffix(".raw.mp4")
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

    caption, caption_until = "", -1
    for f in range(start, end):
        ok, frame = cap.read()
        if not ok:
            break
        i = f - start
        m = base.copy()

        for lf, (lx, ly) in landings:  # landing marks stay up for 3 s
            if lf <= f < lf + 3 * fps:
                cv2.drawMarker(m, to_map(lx, ly), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 18, 3)

        # players: Kalman-smoothed positions (bridged through short occlusions)
        rows = dots.get(f)
        if rows is not None:
            for r in rows.itertuples():
                q = to_map(r.sx, r.sy)
                color = TEAM_BGR.get(r.team, (200, 200, 200))
                cv2.circle(m, q, 11, color, -1, cv2.LINE_AA)
                cv2.circle(m, q, 11, (255, 255, 255), 2 if r.airborne else 1, cv2.LINE_AA)
                label = _label(r.number, slot_of.get(r.player_id, ""))
                cv2.putText(m, label, (q[0] - 5 * len(label), q[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                            (255, 255, 255), 1, cv2.LINE_AA)
        if side_by_side and f in boxes:
            for r in boxes[f].itertuples():
                x1, y1, x2, y2 = map(int, (r.x1, r.y1, r.x2, r.y2))
                cv2.rectangle(frame, (x1, y1), (x2, y2), TEAM_BGR[r.team], 2)  # same weight: no blinking
                cv2.putText(frame, r.player_id, (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, TEAM_BGR[r.team], 2)

        # ball: 3-D flight fit (floor shadow + height) or, failing that, touch-to-touch estimate
        xyz = a.ball_xyz[i]
        if not np.isnan(xyz[0]):
            g = to_map(xyz[0], xyz[1])
            lift = int(min(max(xyz[2], 0.0), 8.0) * 6)  # draw the ball above its shadow by its height
            cv2.ellipse(m, g, (7, 4), 0, 0, 360, (30, 30, 30), -1, cv2.LINE_AA)
            cv2.line(m, g, (g[0], g[1] - lift), (220, 220, 220), 1, cv2.LINE_AA)
            cv2.circle(m, (g[0], g[1] - lift), 7, BALL_BGR, -1, cv2.LINE_AA)
            cv2.putText(m, f"{xyz[2]:.1f}m", (g[0] + 9, g[1] - lift), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        (255, 255, 255), 1, cv2.LINE_AA)
        elif not np.isnan(ball_est[i, 0]):
            cv2.circle(m, to_map(*ball_est[i]), 7, BALL_BGR, 2, cv2.LINE_AA)  # hollow = rough estimate
        if side_by_side and not np.isnan(a.ball[i, 0]):
            bx, by = map(int, a.ball[i])
            cv2.circle(frame, (bx, by), 14, BALL_BGR, 3)

        if f in captions:
            caption, caption_until = captions[f], f + int(1.5 * fps)
        score = next((s for sf, s in reversed(score_at) if sf <= f), {"A": 0, "B": 0})
        cv2.putText(m, f"A {score['A']} - {score['B']} B", (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        if f <= caption_until:
            cv2.putText(m, caption, (260, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.75, BALL_BGR, 2)

        if side_by_side:
            m = np.hstack([cv2.resize(frame, (src_w, src_h)), m])
        writer.write(m)
    writer.release()
    cap.release()

    if shutil.which("ffmpeg"):  # re-encode to H.264 so browsers/phones play it
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-crf", "23", str(out_path)], check=True)
        raw.unlink()
    else:
        raw.rename(out_path)
    return out_path


# ---------------------------------------------------------------- learned actions overlay

def render_actions(video: str, meta: dict, touches, rallies, balls, out: Path, pad_s: float = 2.0,
                   width: int = 1280, players=None) -> Path:
    """Source video cut to the rallies of `theia actions`, with the ball, each touch's action
    and team as it happens, the rally's sequence so far and the running score."""
    import pandas as pd

    fps = meta["fps"]
    scale = width / meta["width"]
    size = (width, int(round(meta["height"] * scale)))
    ball = balls.groupby("frame")[["x", "y"]].first()
    ring = {int(r.frame): r for r in players.itertuples()} if players is not None and len(players) else {}
    pad = int(pad_s * fps)
    segs = []
    prev = {"A": 0, "B": 0}
    for r in rallies.itertuples():
        a, b = int(round(r.start_s * fps)) - pad, int(round(r.end_s * fps)) + pad
        segs.append((a, b, r, dict(prev)))
        prev = {"A": int(r.score_A), "B": int(r.score_B)}
    touches = touches.sort_values("frame")

    raw = out.with_suffix(".raw.mp4")
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    cap = cv2.VideoCapture(str(video))
    pos = 0
    for a, b, r, before in segs:
        while pos < a:  # decode forward; seeking HEVC is slow and imprecise
            cap.grab()
            pos += 1
        rt = touches[(touches.frame >= a) & (touches.frame <= b)]
        for f in range(a, b + 1):
            ok, img = cap.read()
            pos += 1
            if not ok:
                break
            img = cv2.resize(img, size)
            for k in range(8, -1, -1):  # ball: glowing dot with a short fading trail
                if f - 2 * k in ball.index:
                    bx, by = ball.loc[f - 2 * k]
                    _dot(img, (int(bx * scale), int(by * scale)), 7 if k == 0 else 3, (43, 212, 255), 1.0 if k == 0 else 0.5 * (1 - k / 9))
            done = rt[rt.frame <= f]
            if len(done):
                t = done.iloc[-1]
                if f - t.frame < 1.2 * fps:  # the player at the touch: ring on the floor, number and action
                    col = RING_BGR.get(t.decoded_team, RING_BGR["A"])
                    p = ring.get(int(t.frame))
                    text = ACTION_NAME.get(t.decoded, t.decoded)
                    if p is not None:
                        x1, y1, x2, y2 = (float(p.x1) * scale, float(p.y1) * scale, float(p.x2) * scale, float(p.y2) * scale)
                        cx, rw = int((x1 + x2) / 2), max(18, int((x2 - x1) * 0.75))
                        shade = img.copy()
                        cv2.ellipse(shade, (cx, int(y2)), (rw, int(rw * 0.3)), 0, 0, 360, col, -1, cv2.LINE_AA)
                        cv2.addWeighted(shade, 0.3, img, 0.7, 0, img)
                        cv2.ellipse(img, (cx, int(y2)), (rw, int(rw * 0.3)), 0, 0, 360, col, 2, cv2.LINE_AA)
                        if pd.notna(p.number):
                            text = f"#{int(p.number)} {text}"
                        _chip(img, text, cx, int(y1) - 14, col)
                    else:
                        _chip(img, text, size[0] // 2, 110, col)
            score = before if f <= int(round(r.end_s * fps)) else {"A": int(r.score_A), "B": int(r.score_B)}
            live = f <= int(round(r.end_s * fps)) + int(1.2 * fps)
            frac = min(1.0, max(0.0, (f / fps - r.start_s) / max(1.0, r.end_s - r.start_s)))
            _card(img, 14, 14, 270, 74)
            cv2.putText(img, "THEIA ANALYSIS", (30, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (210, 210, 210), 1, cv2.LINE_AA)
            cv2.circle(img, (34, 58), 6, (160, 214, 76) if live else (163, 134, 124), -1, cv2.LINE_AA)
            cv2.putText(img, "RALLY LIVE" if live else "POINT", (50, 66), cv2.FONT_HERSHEY_DUPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.rectangle(img, (30, 78), (268, 81), (90, 90, 90), -1)
            cv2.rectangle(img, (30, 78), (30 + int(238 * frac), 81), (160, 214, 76), -1)
            head = f"Rally {r.rally}   A {score['A']} - {score['B']} B"
            if f > int(round(r.end_s * fps)) and isinstance(r.winner, str):
                head += f"   point {r.winner}"
            seq = "  >  ".join(f"{ACTION_NAME.get(t.decoded, t.decoded)}" for t in done.itertuples())[-70:]
            _pill(img, 14, size[1] - 52, head + ("   |   " + seq if seq else ""))
            writer.write(img)
    cap.release()
    writer.release()
    if shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-c:v", "libx264", "-crf", "23",
                        "-preset", "veryfast", "-pix_fmt", "yuv420p", str(out)], check=True)
        raw.unlink()
    else:
        raw.rename(out)
    return out


ACTION_NAME = {"reception": "pass", "attack": "spike", "free-ball": "free ball"}


def _round(img, x, y, w, h, color, alpha):
    """Filled rounded rectangle blended over the frame."""
    shade, r = img.copy(), h // 2 if h < 40 else 12
    cv2.rectangle(shade, (x + r, y), (x + w - r, y + h), color, -1)
    cv2.rectangle(shade, (x, y + r), (x + w, y + h - r), color, -1)
    for cx, cy in ((x + r, y + r), (x + w - r, y + r), (x + r, y + h - r), (x + w - r, y + h - r)):
        cv2.circle(shade, (cx, cy), r, color, -1, cv2.LINE_AA)
    cv2.addWeighted(shade, alpha, img, 1 - alpha, 0, img)


def _card(img, x, y, w, h):
    _round(img, x, y, w, h, (30, 21, 12), 0.78)


def _pill(img, x, y, text):
    (w, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    _round(img, x, y, w + 28, 30, (30, 21, 12), 0.78)
    cv2.putText(img, text, (x + 14, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)


def _chip(img, text, cx, y, color):
    (w, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    _round(img, cx - w // 2 - 8, y - 22, w + 16, 24, color, 1.0)
    cv2.putText(img, text, (cx - w // 2, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (16, 24, 7), 2, cv2.LINE_AA)


def _dot(img, c, r, color, alpha):
    glow = img.copy()
    cv2.circle(glow, c, r * 2, color, -1, cv2.LINE_AA)
    cv2.addWeighted(glow, 0.35 * alpha, img, 1 - 0.35 * alpha, 0, img)
    solid = img.copy()
    cv2.circle(solid, c, r, color, -1, cv2.LINE_AA)
    cv2.addWeighted(solid, alpha, img, 1 - alpha, 0, img)


def _tag(img, text, org, color, scale):
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    x, y = org
    cv2.rectangle(img, (x - 6, y - h - 8), (x + w + 6, y + 8), color, -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)

