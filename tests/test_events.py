"""End-to-end check of contacts -> rallies -> stats on a synthetic top-down scene.

No video or model needed: we fabricate player boxes and a piecewise-linear ball path
whose corners are touches and floor bounces, then assert the box score.
"""
import numpy as np
import pandas as pd
import pytest

from theia.court import Court
from theia.events import build_rallies, detect_contacts
from theia.settings import Settings
from theia.stats import player_stats

FPS = 30.0
FRAME_H = 600
BOX_W, BOX_H = 40, 90


def img(x, y):
    return 100 + 50 * x, 100 + 40 * y


COURT = Court.from_points([img(0, 0), img(18, 0), img(18, 9), img(0, 9)], [(0, 0), (18, 0), (18, 9), (0, 9)])

PLAYERS = {  # player_id: court position (players stand still; only the ball matters here)
    "A#1": (-1.0, 4.5),   # server A
    "A#2": (3.0, 4.0),
    "A#3": (8.0, 5.0),
    "A#4": (8.0, 7.0),
    "B#5": (15.0, 4.0),
    "B#6": (10.5, 6.0),
    "B#7": (10.5, 2.0),
    "B#8": (9.5, 6.5),    # blocker, right at the net
    "B#9": (19.0, 4.5),   # server B
}


def hand(pid):
    u, v = img(*PLAYERS[pid])
    return u, v - 70  # upper body, inside the reach box


def build_scene(scripts, leg=15, hold=10, gap=90):
    """scripts: list of rallies, each a list of ("player", id) / ("floor", (x, y)) waypoints."""
    pts = []  # ball image position per frame, None = not visible
    for script in scripts:
        first = hand(script[0][1])
        pts += [first] * hold  # server holds the ball
        prev = first
        for kind, what in script[1:]:
            nxt = hand(what) if kind == "player" else img(*what)
            for w in np.linspace(0, 1, leg + 1)[1:]:
                pts.append((prev[0] + w * (nxt[0] - prev[0]), prev[1] + w * (nxt[1] - prev[1])))
            prev = nxt
        for i in range(1, 7):  # bounce up and away, then the ball leaves the frame
            pts.append((prev[0] - 3 * i, prev[1] - 10 * i))
        pts += [None] * gap
    ball = np.array([(np.nan, np.nan) if p is None else p for p in pts], dtype=float)

    rows = []
    for f in range(len(ball)):
        for tid, (pid, (x, y)) in enumerate(PLAYERS.items()):
            u, v = img(x, y)
            rows.append(dict(frame=f, track_id=tid, x1=u - BOX_W / 2, y1=v - BOX_H, x2=u + BOX_W / 2, y2=v,
                             cx=x, cy=y, team=pid[0], number=int(pid[2:]), player_id=pid))
    return ball, pd.DataFrame(rows)


SCRIPTS = [
    # 1. B side-out: reception, set, kill into A's court
    [("player", "A#1"), ("player", "B#5"), ("player", "B#6"), ("player", "B#7"), ("floor", (4.0, 5.0))],
    # 2. ace: serve lands untouched in B's court
    [("player", "A#1"), ("floor", (14.0, 5.0))],
    # 3. stuff block: A attack is blocked back down onto A's side
    [("player", "B#9"), ("player", "A#2"), ("player", "A#3"), ("player", "A#4"), ("player", "B#8"), ("floor", (7.0, 6.0))],
    # 4. service error: long
    [("player", "A#1"), ("floor", (18.8, 8.5))],  # past the endline, clear of B#9
]


@pytest.fixture(scope="module")
def result():
    s = Settings()
    ball, players = build_scene(SCRIPTS)
    contacts = detect_contacts(ball, 0, FPS, FRAME_H, players, COURT, s)
    rallies = build_rallies(contacts, ball, 0, FPS, COURT, s)
    stats = player_stats(rallies).set_index("player")
    return contacts, rallies, stats


def test_rally_outcomes(result):
    _, rallies, _ = result
    assert [r.winner for r in rallies] == ["B", "A", "B", "B"]
    assert [r.serving_team for r in rallies] == ["A", "A", "B", "A"]


def test_actions(result):
    _, rallies, _ = result
    assert [t.action for t in rallies[0].touches] == ["serve", "reception", "set", "attack"]
    assert [t.action for t in rallies[2].touches] == ["serve", "reception", "set", "attack", "block"]


def test_box_score(result):
    _, _, st = result
    assert st.loc["A#1", ["serves", "aces", "service_errors"]].tolist() == [3, 1, 1]
    assert st.loc["B#7", ["attacks", "kills", "points"]].tolist() == [1, 1, 1]
    assert st.loc["B#6", "sets"] == 1
    assert st.loc["B#8", ["block_points", "points"]].tolist() == [1, 1]
    assert st.loc["A#4", ["attacks", "attack_errors"]].tolist() == [1, 1]
    assert st.loc["TEAM B", "points"] == 2  # kill + block (the service error is A's error, not a B player point)


def test_pre_serve_bounce_is_ignored():
    s = Settings()
    x, y = PLAYERS["A#1"]
    script = [("player", "A#1"), ("floor", (x + 0.3, y + 0.5)), ("player", "A#1"), ("floor", (14.0, 5.0))]
    ball, players = build_scene([script])
    rallies = build_rallies(detect_contacts(ball, 0, FPS, FRAME_H, players, COURT, s), ball, 0, FPS, COURT, s)
    assert len(rallies) == 1 and rallies[0].note == "ace"
