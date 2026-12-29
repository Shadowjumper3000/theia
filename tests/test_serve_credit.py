"""Who gets an ace or a serve error: the same answer for the stats files and the web analytics."""
import json

import pandas as pd

from theia.events import Rally, Touch, credit_rally, serve_point
from theia.stats import merge_stats, player_stats


def rally(winner, actions, landing=None):
    """actions: (team, action); the first is A's serve."""
    r = Rally(1, "A", [Touch(i, t, t, (0.0, 0.0), a) for i, (t, a) in enumerate(actions)], 0, 90, "ball", winner=winner)
    r.landing_xy = landing
    credit_rally(r)
    return player_stats([r]).set_index("player").loc["TEAM A", ["aces", "service_errors", "unclear"]].tolist()


def test_an_ace_needs_the_failed_reception_and_a_lone_serve_is_unclear():
    serve = ("A", "serve")
    assert rally("A", [serve, ("B", "reception")]) == [1, 0, 0]
    assert rally("A", [serve]) == [0, 0, 1]
    assert rally("A", [serve, ("B", "block")]) == [0, 0, 1]
    assert rally("B", [serve]) == [0, 0, 1]
    assert rally("A", [serve], landing=(1, 1)) == [1, 0, 0]  # seen landing: evidence
    assert rally("B", [serve], landing=(1, 1)) == [0, 1, 0]
    assert serve_point("B", "A", [("B", "reception")]) is None


def test_merging_stats_written_before_the_unclear_column():
    new = player_stats([Rally(1, "A", [Touch(0, "A", "A", (0, 0), "serve")], 0, 9, "ball", credits=[("A", "unclear")])])
    m = merge_stats([new.drop(columns="unclear"), new]).set_index("player")
    assert m.loc["TEAM A", "unclear"] == 1


def test_analytics_and_player_rows_count_the_same_way(tmp_path, monkeypatch):
    monkeypatch.setenv("THEIA_HOME", str(tmp_path))
    from theia import fixes, web

    (tmp_path / "input" / "web").mkdir(parents=True)
    (tmp_path / "work" / "web" / "s1").mkdir(parents=True)
    out = tmp_path / "output" / "web"
    out.mkdir(parents=True)
    (tmp_path / "input" / "web" / "game.json").write_text(json.dumps(
        {"id": "web", "video": "v", "teams": {}, "sets": {"s1": {"match": "m"}}, "matches": {"m": {}}}))
    (tmp_path / "work" / "web" / "s1" / "meta.json").write_text('{"fps": 10}')
    # A serves: an ace (reception seen), a lone serve won, a lone serve lost
    pd.DataFrame([{"rally": i + 1, "start_s": s, "end_s": s + 1, "serving_team": "A", "server": "A", "touches": n,
                   "sequence": "", "end": "", "winner": w} for i, (s, n, w) in enumerate([(0, 2, "A"), (20, 1, "A"), (40, 1, "B")])]
                 ).to_csv(out / "s1_ball_rallies.csv", index=False)
    touches = [(0, "serve", "A"), (10, "reception", "B"), (200, "serve", "A"), (400, "serve", "A")]
    pd.DataFrame(touches, columns=["frame", "decoded", "decoded_team"]).to_csv(out / "s1_ball_touches.csv", index=False)
    pd.DataFrame(columns=["frame"]).to_csv(out / "s1_ball_players.csv", index=False)
    monkeypatch.setattr("theia.who.trusted_reads", lambda *a: pd.DataFrame(
        {"frame": [f for f, _, _ in touches], "number": 7, "action": [a for _, a, _ in touches], "state": "set", "guess": None}))
    fixes.set_adds("s1", [{"start_s": 60, "end_s": 63, "serving_team": "A", "winner": "B"}])  # nothing detected: not judged

    a = web.api_analytics("m")
    assert [a["stats"]["A"][k] for k in ("aces", "unclear_serves", "errors")] == [1, 2, {}]
    row = a["players"]["numbers"][7]
    assert (row["aces"], row["unclear"], row["errors"]) == (1, 2, {})
