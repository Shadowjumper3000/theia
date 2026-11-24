import numpy as np

from theia.actions import split_of
from theia.actions import legal_score


def test_legal_set_scores():
    assert legal_score(25, 23, 25) and legal_score(26, 24, 25) and legal_score(15, 13, 15)
    assert not legal_score(25, 24, 25) and not legal_score(27, 24, 25) and not legal_score(22, 14, 25)


def test_split_is_stable_per_minute_and_covers_all_three():
    f = np.arange(0, 30 * 3600, 30 * 60)  # one candidate per minute for an hour at 30 fps
    s = split_of("game_1", f, 30.0)
    assert (s == split_of("game_1", f, 30.0)).all()
    assert set(s) == {"train", "validation", "test"} and (s == "train").mean() > 0.5
    assert len(set(split_of("game_1", [0, 600, 1200], 30.0))) == 1  # same minute, same split


def test_rallies_after_the_set_ended_are_flagged_not_dropped():
    import pandas as pd

    from theia.actions import rally_reasons, set_end_index
    a, b = [0, 1, 1, 2, 3, 3, 3, 4, 5], [1, 1, 2, 2, 2, 3, 4, 4, 4]
    R = pd.DataFrame({"score_A": a + [5] * 25, "score_B": b + list(range(5, 30))})
    end = set_end_index(R, 25)
    assert R.score_B[end] == 25 and R.score_A[end] == 5
    R["winner"] = "B"
    R["sequence"] = "B serve > A reception > B block"
    why = rally_reasons(R, 1)
    assert len(why) == len(R) and not any(why[: end + 1]) and all("after the set's last point" in w for w in why[end + 1:])


def test_incomplete_rallies_are_flagged():
    import pandas as pd

    from theia.actions import rally_reasons
    R = pd.DataFrame({"score_A": [0, 0, 0, 0], "score_B": [1, 1, 1, 1], "winner": ["B", "B", None, "B"],
                      "sequence": ["B serve > A reception > A set", "B serve > B serve", "A reception > A set > A attack",
                                   "A serve > B reception > B set > B attack > A dig"]})
    w = rally_reasons(R, 1)
    assert any("set" in x for x in w[0]) and "serve counted twice" in w[1]
    assert "no point decided" in w[2] and "no serve found" in w[2] and w[3] == []
