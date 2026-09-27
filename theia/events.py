"""Ball contacts -> rallies -> labelled actions -> who won the point and why.

Contacts are found where the ball's image-space velocity changes abruptly (a free
ball only follows gravity, so any sharp change is a hit, a bounce or the net).
Each contact is attributed to the player whose reach box contains the ball, or to
the floor when the ball bounces with nobody around it. The floor is the only place
the image -> court homography is exact for the ball, which is what lets us call
in/out on landings.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .court import LENGTH, NET_X, WIDTH, Court, in_bounds, other, side_of
from .settings import Settings


@dataclass
class Contact:
    frame: int
    kind: str  # "player" | "floor" | "other"
    image_xy: tuple[float, float]
    court_xy: tuple[float, float] | None  # player's feet, or the landing spot for floor contacts
    player_id: str | None = None
    team: str | None = None
    dv: float = 0.0
    style: str | None = None  # from pose: "overhead" / "platform"


@dataclass
class Touch:
    frame: int
    player_id: str
    team: str
    court_xy: tuple[float, float]
    action: str = "pass"  # serve, reception, dig, set, attack, block, pass
    style: str | None = None


@dataclass
class Rally:
    rally_id: int
    serving_team: str
    touches: list[Touch]
    start_frame: int
    end_frame: int = 0
    end_reason: str = ""  # floor | whistle | lost
    landing_xy: tuple[float, float] | None = None
    winner: str | None = None
    credits: list[tuple[str, str]] = field(default_factory=list)  # (player_id, stat)
    note: str = ""


# ---------------------------------------------------------------- contacts

def detect_contacts(ball: np.ndarray, start: int, fps: float, frame_h: int,
                    players: pd.DataFrame, court: Court, s: Settings,
                    pose: dict[tuple[int, int], np.ndarray] | None = None) -> list[Contact]:
    k = max(2, int(round(s.contact_window_s * fps)))
    n = len(ball)
    if n < 2 * k + 1:
        return []
    valid = ~np.isnan(ball[:, 0])
    # velocity before/after each frame, in frame heights per second
    vb = np.full((n, 2), np.nan)
    va = np.full((n, 2), np.nan)
    vb[k:] = (ball[k:] - ball[:-k]) / k * fps / frame_h
    va[:-k] = (ball[k:] - ball[:-k]) / k * fps / frame_h
    win_ok = np.array([valid[max(0, t - k): t + k + 1].all() and k <= t < n - k for t in range(n)])

    dv = np.linalg.norm(va - vb, axis=1)
    sb, sa = np.linalg.norm(vb, axis=1), np.linalg.norm(va, axis=1)
    cos = np.einsum("ij,ij->i", vb, va) / np.maximum(sb * sa, 1e-9)
    angle = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    ratio = np.maximum(sa, 1e-6) / np.maximum(sb, 1e-6)
    cand = win_ok & (dv >= s.contact_dv) & (
        (angle >= s.contact_min_angle_deg) | (ratio >= 1.5) | (ratio <= 1 / 1.5)
    )

    # non-maximum suppression: strongest change wins within min separation
    sep = max(1, int(round(s.contact_min_sep_s * fps)))
    order = sorted(np.flatnonzero(cand), key=lambda t: -dv[t])
    taken: list[int] = []
    for t in order:
        if all(abs(t - u) >= sep for u in taken):
            taken.append(t)

    by_frame = {f: g for f, g in players.groupby("frame")} if not players.empty else {}
    contacts = [
        _attribute(t + start, ball[t], vb[t], va[t], dv[t], by_frame, court, s, pose or {})
        for t in sorted(taken)
    ]
    return contacts


def _pose_near(pose, frame: int, track_id: int):
    for f in (frame, frame - 1, frame + 1):
        kp = pose.get((f, int(track_id)))
        if kp is not None:
            return kp
    return None


def _attribute(frame, bxy, vb, va, dv, by_frame, court: Court, s: Settings, pose) -> Contact:
    """Who (or what) changed the ball's direction. Among players whose reach box holds the
    ball, pose (hands at the ball) wins over box geometry: from a low camera the ball can
    overlap several players in the image."""
    from .pose import hand_distance, touch_style

    bx, by = float(bxy[0]), float(bxy[1])
    rows = by_frame.get(frame)
    cands = []
    if rows is not None:
        for r in rows.itertuples():
            w, h = r.x2 - r.x1, r.y2 - r.y1
            if (r.x1 - s.reach_side * w <= bx <= r.x2 + s.reach_side * w
                    and r.y1 - s.reach_above_head * h <= by <= r.y2):
                d_box = np.hypot(bx - (r.x1 + r.x2) / 2, by - (r.y1 + 0.25 * h)) / h
                kp = _pose_near(pose, frame, getattr(r, "raw_track_id", r.track_id)) if pose else None  # pose uses tracker ids
                d_hand = hand_distance(kp, (bx, by), h) if kp is not None else np.inf
                cands.append((r, d_box, d_hand, kp))
    best = style = None
    if cands:
        by_hand = [c for c in cands if c[2] <= 0.5]
        r, _, _, kp = min(by_hand, key=lambda c: c[2]) if by_hand else min(cands, key=lambda c: c[1])
        best = r
        style = touch_style(kp, r.y2 - r.y1) if kp is not None else None
    bouncing = vb[1] > 0 and va[1] < 0.2 * abs(vb[1])  # moving down in the image, then up / stopped
    if best is not None:
        near_feet = by >= best.y2 - 0.15 * (best.y2 - best.y1)
        if not (near_feet and bouncing):
            return Contact(frame, "player", (bx, by), (float(best.cx), float(best.cy)),
                           best.player_id, best.team, float(dv), style)
    if bouncing:
        land = court.to_court([[bx, by]])[0]
        m = s.floor_margin_m  # a "bounce" projecting far off court was really in the air (missed touch)
        if -m <= land[0] <= LENGTH + m and -m <= land[1] <= WIDTH + m:
            return Contact(frame, "floor", (bx, by), (float(land[0]), float(land[1])), dv=float(dv))
    return Contact(frame, "other", (bx, by), None, dv=float(dv))


# ---------------------------------------------------------------- rallies

def _is_serve_position(c: Contact, s: Settings) -> bool:
    x = c.court_xy[0]
    return (c.team == "A" and x <= s.serve_zone_m) or (c.team == "B" and x >= LENGTH - s.serve_zone_m)


def build_rallies(contacts: list[Contact], ball: np.ndarray, start: int, fps: float,
                  court: Court, s: Settings, whistles: list[int] | None = None) -> list[Rally]:
    """Rally state machine over contacts. `whistles` (frames) close an open rally: the
    referee has called the point even if the ball's end was not seen."""
    valid = ~np.isnan(ball[:, 0])
    gap_frames = int(s.rally_gap_s * fps)
    merge_frames = int(s.same_player_merge_s * fps)
    rallies: list[Rally] = []
    cur: Rally | None = None

    def ball_lost_between(f0: int, f1: int) -> bool:
        seg = ~valid[f0 - start: f1 - start]
        if not seg.any():
            return False
        d = np.diff(np.concatenate([[0], seg.astype(int), [0]]))
        return int((np.flatnonzero(d == -1) - np.flatnonzero(d == 1)).max()) > gap_frames

    def close(r: Rally, reason: str, end_frame: int, landing=None):
        r.end_reason, r.end_frame, r.landing_xy = reason, end_frame, landing
        rallies.append(r)

    def open_if_serve(c: Contact) -> Rally | None:
        if c.kind == "player" and _is_serve_position(c, s):
            t = Touch(c.frame, c.player_id, c.team, c.court_xy, "serve", c.style)
            return Rally(len(rallies) + 1, c.team, [t], c.frame)
        return None

    pending_whistles = sorted(whistles or [])

    def whistle_before(frame: int) -> int | None:
        """First whistle up to `frame` that can end the open rally (not the serve whistle)."""
        while pending_whistles and pending_whistles[0] <= frame:
            w = pending_whistles.pop(0)
            if cur is not None and w > cur.start_frame + 0.5 * fps:
                return w
        return None

    for c in contacts:
        w = whistle_before(c.frame)
        if cur is not None and w is not None:
            close(cur, "whistle", w, _estimate_lost_landing(ball, cur.touches[-1].frame, start, court))
            cur = None
        if cur is not None and ball_lost_between(cur.touches[-1].frame, c.frame):
            close(cur, "lost", cur.touches[-1].frame, _estimate_lost_landing(ball, cur.touches[-1].frame, start, court))
            cur = None
        if cur is None:
            cur = open_if_serve(c)
            continue

        serve_only = len(cur.touches) == 1
        last = cur.touches[-1]
        if c.kind == "floor":
            if serve_only and np.hypot(c.court_xy[0] - last.court_xy[0], c.court_xy[1] - last.court_xy[1]) < s.bounce_radius_m:
                cur = None  # server bouncing the ball before serving
                continue
            close(cur, "floor", c.frame, c.court_xy)
            cur = None
        elif c.kind == "player":
            if serve_only and c.player_id == last.player_id:
                # catch / toss / hit by the server: the last of these is the serve
                cur = open_if_serve(c) or cur
            elif serve_only and c.team == cur.serving_team and c.frame - last.frame <= s.serve_pass_s * fps:
                cur = open_if_serve(c)  # teammate touched it right away: that wasn't a serve
            elif c.player_id == last.player_id and c.frame - last.frame <= merge_frames:
                last.frame = c.frame  # same player twice in a row: one touch
            else:
                cur.touches.append(Touch(c.frame, c.player_id, c.team, c.court_xy, style=c.style))
    if cur is not None:
        w = whistle_before(10**12)
        reason, end = ("whistle", w) if w is not None else ("lost", cur.touches[-1].frame)
        close(cur, reason, end, _estimate_lost_landing(ball, cur.touches[-1].frame, start, court))

    rallies = [r for r in rallies if not (r.end_reason == "lost" and len(r.touches) == 1 and r.landing_xy is None)]
    for i, r in enumerate(rallies, 1):
        r.rally_id = i
        label_actions(r, s)
        score_rally(r, s)
    infer_winners_from_next_serve(rallies, fps)
    return rallies


def infer_winners_from_next_serve(rallies: list[Rally], fps: float, max_gap_s: float = 90.0) -> None:
    """The team that wins a rally serves the next one. When we couldn't see how a rally
    ended, the next serve tells us who won (unless a whole rally in between was missed,
    which a long gap makes likely)."""
    for r, nxt in zip(rallies, rallies[1:]):
        if r.winner is None and (nxt.start_frame - r.end_frame) <= max_gap_s * fps:
            r.winner, r.note = nxt.serving_team, ""
            # the score is certain, the details are not: only credit players if we saw both
            # teams play the ball (otherwise e.g. missed far-side touches would read as an ace)
            if len({t.team for t in r.touches}) == 2:
                credit_rally(r)
            r.note = f"{r.note} (winner from next serve)".strip()


def _estimate_lost_landing(ball: np.ndarray, last_touch_frame: int, start: int, court: Court):
    """Ball vanished: if it was last seen falling, assume it landed there."""
    i = last_touch_frame - start
    idx = np.flatnonzero(~np.isnan(ball[i:, 0]))
    if len(idx) < 3:
        return None
    j = i + idx[-1]
    tail = ball[max(i, j - 3): j + 1]
    if np.isnan(tail).any() or tail[-1, 1] - tail[0, 1] <= 0:  # not descending in the image
        return None
    p = court.to_court([ball[j]])[0]
    return (float(p[0]), float(p[1]))


# ---------------------------------------------------------------- labelling & scoring

def _possessions(r: Rally) -> list[list[Touch]]:
    groups: list[list[Touch]] = []
    for t in r.touches[1:]:
        if groups and groups[-1][0].team == t.team:
            groups[-1].append(t)
        else:
            groups.append([t])
    return groups


def label_actions(r: Rally, s: Settings) -> None:
    groups = _possessions(r)
    landing_side = side_of(r.landing_xy[0]) if r.landing_xy else None
    for gi, g in enumerate(groups):
        team = g[0].team
        near_net = abs(g[0].court_xy[0] - NET_X)
        if gi > 0 and (near_net <= s.block_zone_m or (g[0].style == "overhead" and near_net <= s.block_zone_m + 1.0)):
            g[0].action = "block"  # a served ball cannot be blocked, hence gi > 0
        play = [t for t in g if t.action != "block"]
        if not play:
            continue
        play[0].action = "reception" if gi == 0 else "dig"
        last_group = gi == len(groups) - 1
        crossed = not last_group or (landing_side is not None and landing_side != team)
        if len(play) >= 2 and (crossed or (last_group and len(play) >= 3)):
            play[-1].action = "attack"
            if len(play) >= 3:  # with two touches the reception/dig itself fed the hitter
                play[-2].action = "set"
        elif len(play) == 1 and crossed and play[0].style == "overhead":
            play[0].action = "attack"  # overhead first touch straight over: tip / overpass attack


def score_rally(r: Rally, s: Settings) -> None:
    if r.landing_xy is None:
        r.note = "outcome unknown"
        return
    lx, ly = r.landing_xy
    last = r.touches[-1]
    if in_bounds(lx, ly, s.line_tolerance_m):
        r.winner = other(side_of(lx))
    else:
        r.winner = other(last.team)  # out: whoever touched it last loses
    credit_rally(r)


def credit_rally(r: Rally) -> None:
    """Hand out aces / kills / blocks / errors once the rally's winner is known."""
    credit = r.credits.append
    last = r.touches[-1]
    S = r.serving_team
    server = r.touches[0]
    after = r.touches[1:]

    if r.winner == S and all(t.team != S for t in after) and len([t for t in after if t.action != "block"]) <= 1:
        credit((server.player_id, "ace"))
        if after:
            credit((after[-1].player_id, "reception_error"))
        r.note = "ace"
        return
    if r.winner != S and not after:
        credit((server.player_id, "service_error"))
        r.note = "service error"
        return

    attacks = [t for t in r.touches if t.action == "attack"]
    if attacks:
        a = attacks[-1]
        rest = r.touches[r.touches.index(a) + 1:]
        if not any(t.team == a.team for t in rest):
            opp = [t for t in rest if t.team != a.team]
            if r.winner == a.team:
                credit((a.player_id, "kill"))
                dug = [t for t in opp if t.action != "block"]
                if dug:
                    credit((dug[-1].player_id, "dig_error"))
                r.note = f"kill {a.player_id}"
                return
            if opp and all(t.action == "block" for t in opp):
                for b in opp:
                    credit((b.player_id, "block_point"))
                credit((a.player_id, "attack_error"))
                r.note = f"stuff block {opp[-1].player_id}"
                return
            if not opp:
                credit((a.player_id, "attack_error"))
                r.note = f"attack error {a.player_id}"
                return
    if last.team != r.winner:
        credit((last.player_id, "error"))
        r.note = f"error {last.player_id}"
