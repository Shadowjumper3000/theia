import numpy as np
import pandas as pd

from theia.who import nearest_person, vote


def test_nearest_person_picks_box_around_ball_and_rejects_far_ones():
    boxes = np.array([[0, 100, 50, 300], [400, 100, 450, 300]], float)
    assert nearest_person(boxes, (25, 200)) == 0
    assert nearest_person(boxes, (430, 60)) == 1  # ball above the head
    assert nearest_person(boxes, (1000, 200)) is None


def test_vote_drops_numbers_read_once():
    d = pd.DataFrame({"number": [14, 14, 3, None], "conf": [0.9, 0.8, 0.7, 0.0]})
    assert list(vote(d)) == [14]
