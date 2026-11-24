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


def test_rallies_after_the_set_ended_are_dropped():
    import pandas as pd

    from theia.actions import trim_to_set_end
    # B runs away to 25-10 after which more "rallies" are found (15-30 in the report): keep up to 25-10 only
    a, b = [0, 1, 1, 2, 3, 3, 3, 4, 5], [1, 1, 2, 2, 2, 3, 4, 4, 4]
    R = pd.DataFrame({"score_A": a + [5] * 25, "score_B": b + list(range(5, 30))})
    t = trim_to_set_end(R, 25)
    assert t.score_B.iloc[-1] == 25 and t.score_A.iloc[-1] == 5 and len(t) < len(R)
    assert len(trim_to_set_end(R.iloc[:12], 25)) == 12  # never reaches a legal end: kept whole, flagged elsewhere
