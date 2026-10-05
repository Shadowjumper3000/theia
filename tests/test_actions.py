import numpy as np

from theia.actions import TOUCHES, decode_rally


def onehot(*actions, p=0.6):
    out = np.full((len(actions), len(TOUCHES)), (1 - p) / (len(TOUCHES) - 1))
    for i, a in enumerate(actions):
        out[i, TOUCHES.index(a)] = p
    return out


def test_grammar_overrides_a_shaky_team_call():
    # serve A, reception/set/attack B; the classifier leans A on the set (0.55)
    acts, teams = decode_rally(onehot("serve", "reception", "set", "attack"), np.array([0.9, 0.2, 0.55, 0.2]))
    assert acts == ["serve", "reception", "set", "attack"]
    assert teams == ["A", "B", "B", "B"]


def test_empty_rally():
    assert decode_rally(np.zeros((0, len(TOUCHES))), np.zeros(0)) == ([], [])
