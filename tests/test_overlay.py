import cv2
import numpy as np
import pandas as pd

from theia.actions import read_touches_csv
from theia.paths import Game
from theia.render import _score_text, _sequence, draw_overlay, one_serve, overlay_state, ring_sure, score_rallies_shown, touch_label, touch_team
from theia.who import accepted_numbers, in_reach


def test_unsure_action_is_just_a_touch():
    assert touch_label("attack", "attack", 0.9, False) == "spike"
    assert touch_label("attack", "attack", 0.79, False) == "touch"  # not sure enough
    assert touch_label("attack", "attack", 0.9, True) == "touch"  # image and trajectory disagree
    assert touch_label("no-touch", "dig", 0.9, False) == "touch"  # the grammar overrode the classifier


def test_unsure_team_is_neutral():
    assert touch_team("A", 0.9) == "A" and touch_team("B", 0.1) == "B"
    assert touch_team("A", 0.6) is None and touch_team("B", 0.36) is None
    assert touch_team("A", 0.1) is None  # the grammar contradicts the team model


def test_only_accepted_numbers_and_only_players_at_the_ball():
    reads = lambda rows: pd.DataFrame(rows, columns=["frame", "number", "conf"])
    parts = {"s1": reads([(1, 7, 0.9), (2, 7, 0.2), (3, 8, 0.9), (4, 9, 0.9), (5, 9, 0.9)]), "s2": reads([(6, np.nan, 0.0)])}
    assert accepted_numbers(parts)["s1"] == {1: 7, 4: 9, 5: 9}  # 2: low confidence, 8: seen once
    assert accepted_numbers(parts, {7: "x"})["s1"] == {1: 7}  # not on the roster
    assert in_reach((0, 100, 50, 200), (25, 60)) and not in_reach((0, 100, 50, 200), (120, 150))


def test_score_is_auto_without_a_sheet_and_an_unknown_winner_moves_nothing():
    R = pd.DataFrame({"rally": [1, 2, 3], "start_s": [0, 10, 20], "end_s": [5, 15, 25], "winner": ["A", None, "B"]})
    s = score_rallies_shown(R)
    assert [r["auto"] for r in s] == [True] * 3
    assert s[1]["winner"] is None and s[1]["after"] == s[1]["before"] == {"A": 1, "B": 0}
    s = score_rallies_shown(R, "BBBBA", {2: 4})  # rally 3 is the sheet's fifth point
    assert not s[2]["auto"] and s[2]["before"] == {"A": 0, "B": 4} and s[2]["after"] == {"A": 1, "B": 4}


def test_ring_only_where_a_bystander_is_unlikely():
    big, small = (500, 600, 620, 900), (500, 500, 560, 700)  # 300 and 200 px tall in a 1080p frame
    assert ring_sure(big, (560, 640), 1080) and ring_sure(big, (560, 530), 1080)  # at the body, just above the head
    assert not ring_sure(big, (560, 500), 1080)  # a third of a body above: probably someone far behind
    assert in_reach(big, (560, 500))  # stats still count it
    assert not ring_sure(small, (530, 540), 1080)  # small box: could be a bystander in front of the toucher


def test_auto_score_says_so():
    state = {"teams": {"A": "Us", "B": "Them"}}
    assert _score_text(state, {"A": 1, "B": 0}, True) == "Us 1 - 0 Them  auto"
    assert "auto" not in _score_text(state, {"A": 1, "B": 0}, False)


def test_caption_drops_whole_actions():
    assert _sequence(["serve", "touch", "block"], limit=17) == "touch  >  block"  # not "rve  >  touch  >  block"
    assert _sequence([]) == ""


def test_a_rally_shows_one_serve():
    touch = lambda f, label="serve", box=None: {"f": f, "label": label, "box": box}
    out = one_serve([touch(30), touch(37, box=[1]), touch(45), touch(60, "pass"), touch(300)],
                    [{"start_s": 1.0, "end_s": 12.0}], 30)
    assert [(t["f"], t["label"]) for t in out] == [(37, "serve"), (60, "pass"), (300, "touch")]


def test_old_csvs_keep_their_disagree_flag(tmp_path):
    p = tmp_path / "t.csv"
    pd.DataFrame({"frame": [1], "disagree_x": [True], "uncertainty_x": [0.2], "disagree_y": [True]}).to_csv(p, index=False)
    assert read_touches_csv(p).disagree[0]


def test_state_and_frame_from_saved_csvs(tmp_path, monkeypatch):
    monkeypatch.setenv("THEIA_HOME", str(tmp_path))
    video = tmp_path / "v.mp4"
    video.touch()
    g = Game.create("g", video)
    g.add_set("s1", None, 0, None)
    sp = g.set("s1")
    (sp.work / "meta.json").write_text('{"fps": 30, "width": 1280, "height": 720}')
    pd.DataFrame({"rally": [1], "start_s": [1.0], "end_s": [4.0], "winner": [None]}).to_csv(sp.out("ball_rallies.csv"), index=False)
    pd.DataFrame({"frame": [30, 60], "action": ["serve", "attack"], "action_p": [0.95, 0.3], "disagree_x": [False, False],
                  "decoded": ["serve", "attack"], "decoded_team": ["A", "A"], "p_a": [0.9, 0.5],
                  "image_xy": ["(600, 300)", "(100, 100)"]}).to_csv(sp.out("ball_touches.csv"), index=False)
    pd.DataFrame({"frame": [30, 60], "x1": [580, 580], "y1": [300, 300], "x2": [640, 640], "y2": [480, 480],
                  "number": [7, 7], "conf": [0.9, 0.9]}).to_csv(sp.out("ball_players.csv"), index=False)
    pd.DataFrame({"frame": [28, 29, 30, 32], "x": [1, 2, 3, 4], "y": [1, 2, 3, 4]}).to_csv(sp.work / "balls_vballnet.csv", index=False)
    s = overlay_state(g, "s1")
    serve, second = s["touches"]
    assert serve == {"f": 30, "label": "serve", "team": "A", "box": [580, 300, 640, 480], "number": 7}
    assert second == {"f": 60, "label": "touch", "team": None, "box": None, "number": None}  # nobody at the ball
    assert s["rallies"][0]["auto"] and s["rallies"][0]["winner"] is None
    # a number that is not accepted (seen once): the ring stays, without a number
    pd.DataFrame({"frame": [30], "x1": [580], "y1": [300], "x2": [640], "y2": [480], "number": [7],
                  "conf": [0.9]}).to_csv(sp.out("ball_players.csv"), index=False)
    first = overlay_state(g, "s1")["touches"][0]
    assert first["box"] and first["number"] is None
    # one hand-labelled touch spread over two candidates is shown once, at the one the model agrees with
    (g.root / "s1_touch_labels.csv").write_text("frame,label,team,group\n30,attack,A,45\n45,attack,A,45\n60,attack,A,45\n")
    assert [(t["f"], t["label"]) for t in overlay_state(g, "s1")["touches"]] == [(60, "spike")]
    blank = np.zeros((720, 1280, 3), np.uint8)
    yellow = lambda img: int(((img[..., 2] > 200) & (img[..., 1] > 150) & (img[..., 0] < 100))[:40 * 5, 300:].sum())
    state = {**s, "ball": [[10, 800, 100], [12, 900, 100]], "touches": []}
    assert yellow(draw_overlay(blank.copy(), state, 12)) > 0
    assert yellow(draw_overlay(blank.copy(), state, 11)) == 0  # no detection: no dot
    assert not draw_overlay(blank.copy(), state, 12)[90:110, 780:820].any()  # and no trail across the gap
    assert draw_overlay(blank.copy(), s, 30).any()
