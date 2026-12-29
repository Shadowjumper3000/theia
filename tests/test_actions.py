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


def _touches(rows):
    import pandas as pd
    return pd.DataFrame(rows, columns=["frame", "rally_seq", "decoded", "decoded_team"])


def test_winner_is_the_next_server():
    from theia.actions import rallies_from_touches
    t = _touches([(0, 0, "serve", "A"), (30, 0, "reception", "B"), (60, 0, "attack", "B"),
                  (900, 1, "serve", "B"), (930, 1, "reception", "A"),
                  (1800, 2, "reception", "B")])  # far serve missed: the reception opens the rally
    r = rallies_from_touches(t, fps=30)
    assert [x.serving_team for x in r] == ["A", "B", "A"]
    assert [x.winner for x in r] == ["B", "A", None]
    assert r[2].touches[0].action == "serve"


def test_labelled_point_only_fills_unknown_winners():
    import pandas as pd
    from theia.actions import rallies_from_touches
    t = _touches([(0, 0, "serve", "A"), (900, 1, "serve", "A")])
    points = pd.DataFrame({"frame": [100, 1000], "team": ["B", "B"]})
    r = rallies_from_touches(t, fps=30, points=points)
    assert [x.winner for x in r] == ["A", "B"]  # next serve beats the key press; last rally from the label


def test_overlapping_labels_of_one_touch_share_one_weight(tmp_path):
    import pandas as pd
    from theia.actions import HUMAN_WEIGHT, load_labels
    pd.DataFrame({"frame": [100, 110, 120, 400], "time_s": [3.3, 3.7, 4.0, 13.3], "label": ["serve"] * 3 + ["set"],
                  "team": ["A"] * 4}).to_csv(tmp_path / "l.csv", index=False)
    w = load_labels(tmp_path / "l.csv", tmp_path).set_index("frame").weight
    assert abs(w[[100, 110, 120]].sum() - HUMAN_WEIGHT) < 1e-9 and w[400] == HUMAN_WEIGHT


def test_keep_touches_hysteresis_pulls_in_neighbours_only():
    import numpy as np

    from theia.actions import keep_touches

    f = np.array([0, 30, 60, 300, 330])  # 30 fps: touches at 0 s, 1 s, 2 s, then 10 s and 11 s
    p = np.array([0.9, 0.3, 0.1, 0.3, 0.1])
    assert list(keep_touches(p, f, 30.0, 0.5)) == [True, False, False, False, False]
    assert list(keep_touches(p, f, 30.0, 0.5, lo=0.25)) == [True, True, False, False, False]  # 10 s is far from any touch


def test_prior_strength_zero_keeps_more_touches_than_full_correction():
    import numpy as np

    from theia.actions import prior_adjust

    rng = np.random.default_rng(0)
    p = np.clip(rng.dirichlet([0.3, 3.0, 0.3], 500), 1e-6, None)  # class 1 = no-touch dominates the candidates
    full, _ = prior_adjust(p, strength=1.0)
    none, _ = prior_adjust(p, strength=0.0)  # strength 0 leaves the classifier as trained
    assert (none[:, 1] < 0.5).sum() > (full[:, 1] < 0.5).sum()


def test_our_team_is_a_swaps_only_while_far():
    import pandas as pd
    from theia.actions import our_team_is_a

    t = pd.DataFrame({"frame": [0, 300, 600], "decoded_team": ["A", "A", "B"], "p_a": [0.9, 0.9, 0.2]})
    o = our_team_is_a(t, "decoded_team", 30.0, [[10, 99]])
    assert list(o.decoded_team) == ["A", "B", "A"]
    assert o.p_a.round(2).tolist() == [0.9, 0.1, 0.8]
    assert our_team_is_a(t, "decoded_team", 30.0, []).equals(t)


def test_fill_stride_bridges_only_neighbouring_samples():
    import pandas as pd
    from theia.vballnet import fill_stride

    b = pd.DataFrame({"frame": [0, 3, 9], "x": [0.0, 30.0, 90.0], "y": [0.0, 3.0, 9.0], "conf": [1.0, 1.0, 1.0]})
    o = fill_stride(b, 3)
    assert o.frame.tolist() == [0, 1, 2, 3, 9]
    assert o.x.round(2).tolist() == [0, 10, 20, 30, 90]
    assert fill_stride(b, 1).equals(b)


def test_render_imports_without_the_player_pipeline():
    from theia.render import render_rallies

    assert callable(render_rallies)
