"""Stage 3: bird's-eye court video (optionally side by side with the annotated source video)."""
from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
import unicodedata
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
# One state (overlay_state) drives both overlays: draw_overlay burns it into video, review.js draws it in the browser.

# shortcut: fixed thresholds measured on one match's held-out hand labels; measure again after a retrain.
SURE_P = 0.8  # an action is named from here on: right 72% of the time on held-out labels (65% from 0.5)
NEUTRAL = (0.35, 0.65)  # p_a in this band: no team
RING_S, LABEL_S, POINT_S = 0.5, 1.2, 1.2  # the box is from the touch frame alone, so the ring goes before the player leaves
TRAIL = 16  # frames
ACTION_NAME = {"reception": "pass", "attack": "spike", "free-ball": "free ball"}
NEUTRAL_BGR = (220, 220, 220)


def touch_label(action, decoded, action_p, disagree) -> str:
    """The action's name, or just "touch" when the classifier is unsure, its two views differ, or the rally
    grammar overrode it (action_p is not the probability of the overriding action)."""
    sure = action_p >= SURE_P and not disagree and action == decoded
    return ACTION_NAME.get(decoded, decoded) if sure else "touch"


def touch_team(team, p_a) -> str | None:
    """`team` if the team model says so on its own as well, else None (where the grammar contradicts it,
    the team is right less than half the time)."""
    if NEUTRAL[0] <= p_a <= NEUTRAL[1] or team != ("A" if p_a > 0.5 else "B"):
        return None
    return team


# Checked by eye on one set (near-team touches): this size rule 33 rings, 33 right. "Exactly one person can reach the
# ball" (who.sole_reach) gave 46 rings, 43 right and 3 wrong (ball detection on a bystander's head), so it does not replace it.
# shortcut: only large players get a ring; switch when the ball position can be trusted against bystanders.
RING_MIN_H = 0.25  # box height / frame height
RING_MAX_ABOVE = 0.25  # ball above the box top, in box heights


def ring_sure(box, ball, frame_h: int) -> bool:
    """Is it safe to draw a ring and number on this player?"""
    from .who import in_reach

    h = box[3] - box[1]
    return bool(h >= RING_MIN_H * frame_h and box[1] - ball[1] <= RING_MAX_ABOVE * h and in_reach(box, ball))


def match_teams(title: str) -> dict:
    """{"A": ours (near), "B": theirs} from a match title like "Us vs Them"."""
    parts = re.split(r"\s+vs\.?\s+", title, maxsplit=1, flags=re.I)
    return {"A": parts[0], "B": parts[1]} if len(parts) == 2 else {"A": "Team A", "B": "Team B"}


def score_rallies_shown(rallies, points: str = "", matched: dict | None = None) -> list[dict]:
    """Score before and after each rally. `matched` {rally position: index into the sheet's `points`}: those come
    from the scoresheet; every other rally counts on from the one before and is marked auto."""
    matched, score, out = matched or {}, {"A": 0, "B": 0}, []
    for j, r in enumerate(rallies.itertuples()):
        i = matched.get(j)
        if i is None:
            before, winner = dict(score), r.winner if r.winner in ("A", "B") else None
        else:
            before, winner = {t: points[:i].count(t) for t in "AB"}, points[i]
        score = {t: before[t] + (winner == t) for t in "AB"}
        out.append({"n": int(r.rally), "start_s": float(r.start_s), "end_s": float(r.end_s), "before": before,
                    "after": score, "winner": winner, "auto": i is None})
    return out


def one_serve(touches: list[dict], rallies: list[dict], fps: float) -> list[dict]:
    """A rally has one serve. Repeats that follow on from it (several candidates of the same hit) are dropped, keeping
    one with a ring if any has it; a "serve" further on is shown as a plain touch. The CSVs stay as they are."""
    drop = set()
    for r in rallies:
        serves = [t for t in touches if t["label"] == "serve"
                  and (r["start_s"] - 0.5) * fps <= t["f"] <= (r["end_s"] + POINT_S) * fps]
        if not serves:
            continue
        hit = serves[:1]
        for t in serves[1:]:
            if t["f"] - hit[-1]["f"] <= LABEL_S * fps:
                hit.append(t)
            else:
                t["label"] = "touch"
        keep = next((t for t in hit if t["box"]), hit[0])
        drop |= {id(t) for t in hit if t is not keep}
    return [t for t in touches if id(t) not in drop]


def overlay_state(game, sid: str, tags: bool = False) -> dict:
    """Everything the overlay shows for one set, from the saved CSVs: ball positions, touches and rallies. With
    `tags`, burn() also reads shirt numbers off the video (slow once, then cached); the browser view does not."""
    import ast
    import json

    import pandas as pd

    from . import fixes
    from .actions import ACTIONS, human_anchors, our_team_is_a, read_touches_csv
    from .players import roster_of
    from .sheet import align_timed, confident, get as get_sheet
    from .who import IMGSZ, Tagger, court_of, nearest_person, trusted_reads

    cfg, sp = game.set_config(sid), game.set(sid)
    meta = json.loads((sp.work / "meta.json").read_text())
    fps, mid = meta["fps"], cfg.get("match") or sid
    sets = [x for x in game.sets() if (game.set_config(x).get("match") or x) == mid]
    state = {"w": meta["width"], "h": meta["height"], "fps": fps,
             "teams": match_teams(game.load().get("matches", {}).get(mid, {}).get("title", "")),
             "ball": [], "touches": [], "rallies": []}
    if tags:
        state["_tags"] = Tagger(sp.work / f"tag_reads_{IMGSZ}.csv", roster_of(mid), court_of(game, sid))
    rp, tp, bp = sp.out("ball_rallies.csv"), sp.out("ball_touches.csv"), sp.work / "balls_vballnet.csv"
    if not rp.exists():
        return state
    R = fixes.apply(sid, pd.read_csv(rp))
    R = R[~R.ignore].reset_index(drop=True)

    points, matched = "", {}
    data = (get_sheet(mid) or {}).get("data")
    k = sets.index(sid) if sid in sets else None
    if data and k is not None and k < len(data["sets"]) and data["sets"][k]["points"]:
        points = data["sets"][k]["points"]
        al = align_timed(points, data["sets"][k].get("first", "A"), R.to_dict("records"))
        matched = {al[q][2]: al[q][1] for q in confident(al)}
    state["rallies"] = score_rallies_shown(R, points, matched)

    if bp.exists():
        B = pd.read_csv(bp).drop_duplicates("frame")
        keep = np.zeros(len(B), bool)
        for r in R.itertuples():  # 5 s around a rally covers the clips' and reels' windows
            keep |= B.frame.between((r.start_s - 5) * fps, (r.end_s + 5) * fps).to_numpy()
        state["ball"] = [[int(f), int(x), int(y)] for f, x, y in zip(B.frame[keep], B.x[keep], B.y[keep]) if x == x]

    if not tp.exists():
        return state
    T = read_touches_csv(tp)
    reads = trusted_reads(sp.out("ball_touches.csv").parent, sid).dropna(subset=["number"])
    numbers = dict(zip(reads.frame, reads.number.astype(int)))
    bx = sp.out("ball_boxes.csv")  # every person at each touch (`theia who`); older runs saved one box per touch
    bx = bx if bx.exists() else sp.out("ball_players.csv")
    people = {int(k): g[["x1", "y1", "x2", "y2"]].dropna().to_numpy()
              for k, g in pd.read_csv(bx).groupby("frame")} if bx.exists() else {}
    labels = game.root / f"{sid}_touch_labels.csv"
    H = our_team_is_a(human_anchors(labels), "team", fps, cfg.get("far", []))
    H = H[H.label.isin(ACTIONS)]
    L = pd.read_csv(labels) if labels.exists() else pd.DataFrame(columns=["frame", "group"])
    group = dict(zip(L.frame, L["group"].fillna(L.frame) if "group" in L else L.frame))  # candidate -> its hand label

    def add(frame, label, team, ball=None):
        box = None
        if team != "B" and ball is not None and frame in people:  # only the near team is read
            i = nearest_person(people[frame], ball)
            box = people[frame][i] if i is not None and ring_sure(people[frame][i], ball, meta["height"]) else None
        state["touches"].append({"f": frame, "label": label, "team": team,
                                 "box": None if box is None else [int(v) for v in box],
                                 "number": next((numbers[f] for f in sorted(range(frame - 3, frame + 4), key=lambda f: abs(f - frame)) if f in numbers), None)
                                 if box is not None else None})

    def ball_of(t):
        xy = getattr(t, "image_xy", None)
        return ast.literal_eval(xy) if isinstance(xy, str) else None

    anchors, labelled = set(H.frame), {}
    for t in T.itertuples():
        g = group.get(t.frame)
        if g in anchors:
            labelled.setdefault(g, []).append(t)
        else:
            add(int(t.frame), touch_label(t.action, t.decoded, t.action_p, bool(getattr(t, "disagree", False))),
                touch_team(t.decoded_team, t.p_a), ball_of(t))
    for h in H[H.label != "no-touch"].itertuples():  # a hand label is no guess: it wins, shown once per labelled touch
        label, team = ACTION_NAME.get(h.label, h.label), h.team if h.team in ("A", "B") else None
        seen = labelled.get(h.frame)
        if seen:  # several candidates of one touch: the one the model is surest is this action
            t = max(seen, key=lambda t: (t.action == h.label, t.action_p))
            add(int(t.frame), label, team, ball_of(t))
        else:  # a touch the model missed
            add(int(h.frame), label, team)
    state["touches"].sort(key=lambda t: t["f"])
    state["touches"] = one_serve(state["touches"], state["rallies"], fps)
    return state


def _ascii(s: str) -> str:
    """OpenCV's fonts draw ASCII only."""
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()


def _sequence(labels: list[str], limit: int = 60) -> str:
    """The latest actions that fit in `limit` characters, whole entries only."""
    text = ""
    for label in reversed(labels):
        longer = f"{label}  >  {text}" if text else label
        if len(longer) > limit:
            break
        text = longer
    return text


def _score_text(state: dict, score: dict, auto: bool) -> str:
    return f"{state['teams']['A']} {score['A']} - {score['B']} {state['teams']['B']}" + ("  auto" if auto else "")


def draw_overlay(img: np.ndarray, state: dict, f: int) -> np.ndarray:
    """Draw source frame number `f`'s overlay onto `img` (any size), in place."""
    fps, scale, u = state["fps"], img.shape[1] / state["w"], img.shape[1] / 1280
    px = lambda v: int(v * u)
    ball = state.get("_ball")
    if ball is None:
        ball = state["_ball"] = {b[0]: (b[1], b[2]) for b in state["ball"]}

    trail = []  # back from this frame, up to the first frame without a detection
    for k in range(TRAIL + 1):
        if f - k not in ball:
            break
        trail.append(ball[f - k])
    for k in range((len(trail) - 1) // 2 * 2, -1, -2):
        bx, by = trail[k]
        _dot(img, (int(bx * scale), int(by * scale)), max(1, px(3 if k else 7)), (43, 212, 255),
             0.5 * (1 - k / (TRAIL + 2)) if k else 1.0)

    t = next((t for t in reversed(state["touches"]) if t["f"] <= f), None)
    live = bool(t) and f - t["f"] <= LABEL_S * fps
    for box, n in state.get("_tagged", {}).get(f, []):
        x1, y1, x2, _ = (v * scale for v in box)
        if live and t["number"] == n:
            continue  # the touch chip already shows it
        _tag(img, str(n), int((x1 + x2) / 2), int(y1), u)
    if live:
        col = RING_BGR.get(t["team"], NEUTRAL_BGR)
        text = " ".join(filter(None, [f"#{t['number']}" if t["number"] is not None else "", t["label"]]))
        if t["team"]:
            text += f" | {state['teams'][t['team']]}"
        cx, top = img.shape[1] // 2, px(130)
        if t["box"]:
            x1, y1, x2, y2 = (v * scale for v in t["box"])
            cx, top = int((x1 + x2) / 2), max(px(30), int(y1) - px(14))
            if f - t["f"] <= RING_S * fps:
                axes = (max(px(18), int((x2 - x1) * 0.75)), max(px(6), int((x2 - x1) * 0.23)))
                shade = img.copy()
                cv2.ellipse(shade, (cx, int(y2)), axes, 0, 0, 360, col, -1, cv2.LINE_AA)
                cv2.addWeighted(shade, 0.3, img, 0.7, 0, img)
                cv2.ellipse(img, (cx, int(y2)), axes, 0, 0, 360, col, max(2, px(2)), cv2.LINE_AA)
        _chip(img, _ascii(text), cx, top, col, u)

    now = f / fps
    r = next((r for r in state["rallies"] if r["start_s"] - 0.5 <= now <= r["end_s"] + POINT_S), None)
    over = r is not None and now > r["end_s"]
    _round(img, px(14), px(14), px(270), px(74), (30, 21, 12), 0.78)
    cv2.putText(img, "THEIA ANALYSIS", (px(30), px(36)), cv2.FONT_HERSHEY_SIMPLEX, 0.42 * u, (210, 210, 210), 1, cv2.LINE_AA)
    dot = (163, 134, 124) if r is None or over else (160, 214, 76)
    cv2.circle(img, (px(34), px(58)), px(6), dot, -1, cv2.LINE_AA)
    cv2.putText(img, "BETWEEN RALLIES" if r is None else "POINT" if over else "RALLY LIVE", (px(50), px(66)),
                cv2.FONT_HERSHEY_DUPLEX, 0.7 * u, (255, 255, 255), 1, cv2.LINE_AA)
    if r is not None:
        frac = min(1.0, max(0.0, (now - r["start_s"]) / max(1.0, r["end_s"] - r["start_s"])))
        cv2.rectangle(img, (px(30), px(78)), (px(268), px(81)), (90, 90, 90), -1)
        cv2.rectangle(img, (px(30), px(78)), (px(30) + int(px(238) * frac), px(81)), (160, 214, 76), -1)
        won = r["winner"]
        head = f"Rally {r['n']}   " + _score_text(state, r["after" if over else "before"], r["auto"])
        if over:
            head += f"   point {state['teams'][won] if won else '?'}"
        seq = _sequence([t["label"] for t in state["touches"] if (r["start_s"] - 0.5) * fps <= t["f"] <= f])
        text = head + ("   |   " + seq if seq and not over else "")
    else:
        done = [r for r in state["rallies"] if r["end_s"] < now]
        last = done[-1] if done else None
        first = state["rallies"][0] if state["rallies"] else None
        if last is None and first is None:
            return img
        text = _score_text(state, last["after"] if last else first["before"], (last or first)["auto"])
    _pill(img, px(14), img.shape[0] - px(52), _ascii(text), u)
    return img


def burn(src, out, state: dict, first_frame: int, width: int | None = None, title: str = "") -> None:
    """Draw the overlay on a cut file whose first frame is source frame `first_frame`; its sound is copied over."""
    cap = cv2.VideoCapture(str(src))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width:
        w, h = width, int(round(h * width / w / 2)) * 2
    enc = subprocess.Popen(
        ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(state["fps"]),
         "-i", "-", "-i", str(src), "-map", "0:v", "-map", "1:a?", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
         "-pix_fmt", "yuv420p", "-c:a", "copy", "-metadata", f"title={title}", "-movflags", "+faststart", str(out)],
        stdin=subprocess.PIPE)
    if "_tags" in state:
        state["_tagged"] = state["_tags"](src, first_frame)
    f = first_frame
    try:
        while True:
            ok, img = cap.read()
            if not ok:
                break
            if width:
                img = cv2.resize(img, (w, h))
            enc.stdin.write(draw_overlay(img, state, f).tobytes())
            f += 1
    finally:
        cap.release()
        enc.stdin.close()
        code = enc.wait()
    if code or f == first_frame:
        raise RuntimeError(f"overlay of {src} failed (ffmpeg {code}, {f - first_frame} frames)")


def render_rallies(video, state: dict, out: Path, only: list[int] | None = None, pad_s: float = 2.0,
                   width: int = 1280) -> Path | None:
    """The video cut to the rallies, with overlay and sound. None if there is nothing to render."""
    from .clips import cut

    rallies = [r for r in state["rallies"] if not only or r["n"] in only]
    if not rallies:
        return None
    with tempfile.TemporaryDirectory() as d:
        end, files = 0.0, []
        for r in rallies:
            a, b = max(end, r["start_s"] - pad_s, 0.0), r["end_s"] + pad_s  # windows never repeat footage
            if b <= a:
                continue
            end = b
            files.append(Path(d) / f"{len(files):04d}.mp4")
            cut(video, a, b, files[-1], state=state, width=width)
        listing = Path(d) / "list.txt"
        listing.write_text("".join(f"file '{p.name}'\n" for p in files))
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-i", str(listing), "-c", "copy",
                        "-movflags", "+faststart", str(out)], check=True)
    return out


def _round(img, x, y, w, h, color, alpha):
    """Filled rounded rectangle blended over the frame."""
    roi = img[max(0, y):y + h + 1, max(0, x):x + w + 1]
    x, y = min(x, 0), min(y, 0)
    shade, r = roi.copy(), h // 2 if h < 40 else 12
    cv2.rectangle(shade, (x + r, y), (x + w - r, y + h), color, -1)
    cv2.rectangle(shade, (x, y + r), (x + w, y + h - r), color, -1)
    for cx, cy in ((x + r, y + r), (x + w - r, y + r), (x + r, y + h - r), (x + w - r, y + h - r)):
        cv2.circle(shade, (cx, cy), r, color, -1, cv2.LINE_AA)
    cv2.addWeighted(shade, alpha, roi, 1 - alpha, 0, roi)


def _pill(img, x, y, text, u):
    (w, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55 * u, 1)
    _round(img, x, y, w + int(28 * u), int(30 * u), (30, 21, 12), 0.78)
    cv2.putText(img, text, (x + int(14 * u), y + int(20 * u)), cv2.FONT_HERSHEY_SIMPLEX, 0.55 * u, (255, 255, 255), 1,
                cv2.LINE_AA)


def _tag(img, text, cx, y, u):
    """A shirt number over a head: small, dark, outlined; unlike the touch ring and its coloured chip."""
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45 * u, 1)
    x0, y0 = cx - w // 2 - int(5 * u), y - h - int(8 * u)
    x1, y1 = x0 + w + int(10 * u), y0 + h + int(8 * u)
    cv2.rectangle(img, (x0, y0), (x1, y1), (30, 21, 12), -1)
    cv2.rectangle(img, (x0, y0), (x1, y1), (235, 235, 235), 1)
    cv2.putText(img, text, (x0 + int(5 * u), y1 - int(4 * u)), cv2.FONT_HERSHEY_SIMPLEX, 0.45 * u, (255, 255, 255), 1, cv2.LINE_AA)


def _chip(img, text, cx, y, color, u):
    (w, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55 * u, 2)
    x = min(max(0, cx - w // 2 - int(8 * u)), max(0, img.shape[1] - w - int(16 * u)))
    _round(img, x, y - int(22 * u), w + int(16 * u), int(24 * u), color, 1.0)
    cv2.putText(img, text, (x + int(8 * u), y - int(5 * u)), cv2.FONT_HERSHEY_SIMPLEX, 0.55 * u, (16, 24, 7), 2, cv2.LINE_AA)


def _dot(img, c, r, color, alpha):
    x0, y0 = max(0, c[0] - 3 * r), max(0, c[1] - 3 * r)
    roi = img[y0:max(0, c[1] + 3 * r), x0:max(0, c[0] + 3 * r)]
    if not roi.size:
        return
    c = (c[0] - x0, c[1] - y0)
    glow = roi.copy()
    cv2.circle(glow, c, r * 2, color, -1, cv2.LINE_AA)
    cv2.addWeighted(glow, 0.35 * alpha, roi, 1 - 0.35 * alpha, 0, roi)
    solid = roi.copy()
    cv2.circle(solid, c, r, color, -1, cv2.LINE_AA)
    cv2.addWeighted(solid, alpha, roi, 1 - alpha, 0, roi)
