import numpy as np
import pandas as pd

from theia import fixes, who
from theia.who import Tracker, decide, player_touches, trusted_reads, windows


def test_vote_needs_agreement_and_respects_the_roster_not_how_a_number_looks():
    assert decide([(69, 0.9)] * 4)["number"] == 69  # unusual is not wrong
    assert decide([(14, 0.9)] * 3)["state"] == "unknown"  # too few
    assert decide([(14, 0.9)] * 4 + [(4, 0.9)] * 2)["state"] == "unknown"  # the track disagrees with itself
    assert decide([(14, 0.9)] * 4 + [(88, 0.9)] * 2, roster={14, 4})["number"] == 14  # 88 is not on the team


def test_tracker_follows_and_gives_up_when_two_people_are_alike():
    t = Tracker()
    a, b = [0, 0, 100, 200], [300, 0, 400, 200]
    assert t.update(np.array([a, b], float)) == [0, 1]
    assert t.update(np.array([[310, 0, 410, 200], [10, 0, 110, 200]], float)) == [1, 0]
    both = np.array([[150, 0, 250, 200], [160, 0, 260, 200]], float)
    t.live = {0: (np.array([155.0, 0, 255, 200]), 0)}
    assert 0 not in t.update(both)  # who is who: start over instead of guessing


def test_windows_cover_rallies_and_loose_touches():
    R = pd.DataFrame({"start_s": [10.0], "end_s": [12.0]})
    assert windows(R, [330, 900], 30) == [(270, 390), (870, 930)]


def test_only_manual_and_confirmed_numbers_count(tmp_path, monkeypatch):
    monkeypatch.setenv("THEIA_HOME", str(tmp_path))
    pd.DataFrame({"frame": [30, 60, 90], "action": ["serve", "attack", "dig"], "decoded_team": "A",
                  "time_s": [1.0, 2.0, 3.0]}).to_csv(tmp_path / "s_ball_touches.csv", index=False)
    pd.DataFrame({"frame": [30, 60, 90], "number": [7, 8, 9], "state": ["confirmed", "unknown", "confirmed"]}
                 ).to_csv(tmp_path / "s_ball_players.csv", index=False)
    d = trusted_reads(tmp_path, "s")  # reads are only suggestions until their precision is shown
    assert d.number.isna().all() and list(d.guess.dropna()) == [7, 9]
    monkeypatch.setattr(who, "AUTO_COUNTS", True)
    assert list(trusted_reads(tmp_path, "s").number.dropna()) == [7, 9]
    fixes.save_number("s", 61, {"number": 14, "action": "attack", "time_s": 2.0})  # set by hand
    fixes.save_number("s", 90, {"number": None, "action": "dig", "time_s": 3.0})  # "that read is wrong"
    fixes.save_number("s", 200, {"number": 14, "action": "block", "time_s": 6.7})  # touch added by hand
    d = trusted_reads(tmp_path, "s")
    assert list(d.state) == ["confirmed", "manual", "unknown", "manual"]
    assert list(player_touches(d, 14).time_s) == [2.0, 6.7] and player_touches(d, 9).empty
    fixes.save_number("s", 60, None)  # back to automatic
    assert list(trusted_reads(tmp_path, "s").state)[1] == "unknown"
