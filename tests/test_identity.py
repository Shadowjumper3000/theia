"""Offline identity on a synthetic segment: 6 v 6, fragmented tracks, spectators."""
import numpy as np
import pandas as pd
import pytest

from theia.identity import Appearance, resolve_identities
from theia.settings import Settings

FPS = 30.0
N = 900  # 30 s


def scene(seed=0):
    rng = np.random.default_rng(seed)
    rows, app = [], []
    tid = 0
    truth = {}  # track_id -> true player
    white, red = np.array([235.0, 128, 128]), np.array([120.0, 175, 150])
    for team, xs, color in (("A", (1, 8.5), white), ("B", (9.5, 17), red)):
        for k in range(6):
            player = f"{team}{k}"
            vec = rng.normal(size=64)
            vec /= np.linalg.norm(vec)
            pos = np.array([rng.uniform(*xs), rng.uniform(1, 8)])
            # the tracker loses the player 3 times: 4 fragments with short gaps
            cuts = np.sort(rng.choice(np.arange(100, N - 100), 3, replace=False))
            bounds = [0, *cuts, N]
            for a, b in zip(bounds, bounds[1:]):
                tid += 1
                truth[tid] = player
                for f in range(a, b - 8):  # 8-frame gap before the next fragment
                    pos = np.clip(pos + rng.normal(0, 0.03, 2), [xs[0], 0.5], [xs[1], 8.5])
                    u, v = 100 + 190 * pos[1], 900 - 30 * pos[0]  # rough perspective: box follows the player
                    rows.append((f, tid, u - 25, v - 150, u + 25, v, 0.9, pos[0], pos[1]))
                    if f % 5 == 0:
                        e = vec + rng.normal(0, 0.15, 64)
                        app.append((f, tid, e / np.linalg.norm(e), color + rng.normal(0, 3, 3)))
    # two seated spectators beside the court and a line judge standing still at a corner
    for pos, box in (((5.0, -2.8), (100, 700, 160, 780)), ((12.0, 11.5), (1500, 300, 1550, 360)),
                     ((-0.5, -0.5), (300, 800, 340, 900))):
        tid += 1
        truth[tid] = "spectator"
        for f in range(N):
            rows.append((f, tid, *map(float, box), 0.9, pos[0] + rng.normal(0, 0.02), pos[1] + rng.normal(0, 0.02)))
    df = pd.DataFrame(rows, columns=["frame", "track_id", "x1", "y1", "x2", "y2", "conf", "cx", "cy"])
    a = Appearance(np.array([r[0] for r in app]), np.array([r[1] for r in app]),
                   np.stack([r[2] for r in app]).astype(np.float32), np.stack([r[3] for r in app]).astype(np.float32))
    return df, a, truth


@pytest.fixture(scope="module")
def result():
    df, app, truth = scene()
    rows, tracklets = resolve_identities(df, app, pd.DataFrame(columns=["frame", "track_id", "number", "conf"]),
                                         FPS, Settings())
    return rows, tracklets, truth


def test_spectators_and_officials_dropped(result):
    _, t, truth = result
    for tid, row in t.iterrows():  # track ids are tracker id * 1000 + piece (split at the net)
        if truth[tid // 1000] == "spectator":
            assert row.status != "player"


def test_six_clean_slots_per_team(result):
    rows, t, truth = result
    players = t[t.status == "player"]
    assert players.groupby("team").slot.nunique().to_dict() == {"A": 6, "B": 6}
    for slot, g in players.groupby("slot"):
        assert len({truth[i // 1000] for i in g.index}) == 1, f"{slot} mixes players"


def test_never_more_than_six_per_team_on_screen(result):
    rows, _, _ = result
    assert rows.groupby(["frame", "team"]).slot.nunique().max() <= 6


def test_confident_number_names_the_slot():
    df, app, truth = scene(1)
    first = next(t for t, p in truth.items() if p == "A0")
    ocr = pd.DataFrame({"frame": [10, 40, 70], "track_id": [first] * 3, "number": [7, 7, 7], "conf": [0.9, 0.8, 0.9]})
    rows, t = resolve_identities(df, app, ocr, FPS, Settings())
    a0 = [i for i in t.index if truth[i // 1000] == "A0"]
    assert set(t.loc[a0, "player_id"]) == {"A#7"}  # all fragments of that player carry the number


def test_without_appearance_only_short_plausible_gaps_join():
    df, _, truth = scene(2)
    rows, t = resolve_identities(df, None, pd.DataFrame(columns=["frame", "track_id", "number", "conf"]), FPS, Settings())
    for slot, g in t[t.status == "player"].groupby("slot"):
        assert len({truth[i // 1000] for i in g.index}) == 1


def test_analyze_imports_and_build_players_runs():
    from theia import analyze
    from theia.court import Court

    corners = [(0, 0), (0, 9), (18, 9), (18, 0)]
    court = Court.from_points([(100 + 190 * y, 900 - 30 * x) for x, y in corners], corners)
    df, app, _ = scene()
    rows, tracklets = analyze.build_players(df.drop(columns=["cx", "cy"]),
                                            pd.DataFrame(columns=["frame", "track_id", "number", "conf"]),
                                            court, FPS, Settings(), app)
    assert {"cx", "cy", "team", "slot", "number", "player_id"} <= set(rows.columns)
    assert not rows.empty and not tracklets.empty
