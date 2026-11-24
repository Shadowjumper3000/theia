import numpy as np

from theia.actions import split_of
from theia.web import legal_score


def test_legal_set_scores():
    assert legal_score(25, 23, 25) and legal_score(26, 24, 25) and legal_score(15, 13, 15)
    assert not legal_score(25, 24, 25) and not legal_score(27, 24, 25) and not legal_score(22, 14, 25)


def test_split_is_stable_per_minute_and_covers_all_three():
    f = np.arange(0, 30 * 3600, 30 * 60)  # one candidate per minute for an hour at 30 fps
    s = split_of("game_1", f, 30.0)
    assert (s == split_of("game_1", f, 30.0)).all()
    assert set(s) == {"train", "validation", "test"} and (s == "train").mean() > 0.5
    assert len(set(split_of("game_1", [0, 600, 1200], 30.0))) == 1  # same minute, same split
