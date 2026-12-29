import numpy as np
import pandas as pd

from theia.actions import TOUCHES, decode_touches, rallies_from_touches


def decode(rows):
    """rows of (frame, classifier's action)."""
    pred = pd.DataFrame({"frame": [f for f, _ in rows], "action": [a for _, a in rows], "p_a": 0.9, "p_touch": 0.9,
                         "p_serve": [0.9 if a == "serve" else 0.0 for _, a in rows]})
    probs = np.array([[0.94 if t == a else 0.01 for t in TOUCHES] for _, a in rows])
    return decode_touches(pred, probs, 30.0)


def test_candidates_of_one_serve_become_one_touch():
    t = decode([(0, "dig"), (8, "serve"), (17, "serve"), (40, "serve"), (90, "reception"), (130, "set")])
    assert list(t.decoded) == ["serve", "reception", "set"]
    assert list(t.frame) == [8, 90, 130]
    assert rallies_from_touches(t, 30.0)[0].start_frame == 0  # the rally still starts at its first candidate


def test_a_serve_never_follows_within_a_rally():
    t = decode([(0, "serve"), (45, "reception"), (90, "set"), (150, "serve")])
    assert list(t.decoded).count("serve") == 1 and len(t) == 4


def test_a_serve_after_silence_opens_its_own_rally():
    t = decode([(0, "serve"), (300, "serve")])
    assert list(t.decoded) == ["serve", "serve"] and t.rally_seq.nunique() == 2
