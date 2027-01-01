import cv2
import numpy as np
import pandas as pd

from theia.actions import read_touches_csv
from theia.paths import Game
from theia.render import _sequence, draw_overlay, one_serve, overlay_state, ring_sure, score_rallies_shown, touch_label, touch_team
from theia.who import in_reach, nearest_person, sole_reach


def test_unsure_action_is_just_a_touch():
    assert touch_label("attack", "attack", 0.9, False) == "spike"
    assert touch_label("attack", "attack", 0.79, False) == "touch"  # not sure enough
    assert touch_label("attack", "attack", 0.9, True) == "touch"  # image and trajectory disagree
    assert touch_label("no-touch", "dig", 0.9, False) == "touch"  # the grammar overrode the classifier


def test_unsure_team_is_neutral():
    assert touch_team("A", 0.9) == "A" and touch_team("B", 0.1) == "B"
    assert touch_team("A", 0.6) is None and touch_team("B", 0.36) is None
    assert touch_team("A", 0.1) is None  # the grammar contradicts the team model


def test_a_score_only_where_the_sheet_confirms_it():
    R = pd.DataFrame({"rally": [1, 2, 3], "start_s": [0, 10, 20], "end_s": [5, 15, 25], "winner": ["A", None, "B"]})
    assert [r["score"] for r in score_rallies_shown(R)] == [None] * 3  # counted winners give no score
    s = score_rallies_shown(R, "BBBBA", {2: 4})  # rally 3 is the sheet's fifth point
    assert [r["score"] for r in s] == [None, None, {"A": 0, "B": 4}]


def test_ring_only_when_exactly_one_person_can_reach_the_ball():
    me, far = [500, 500, 560, 700], [900, 500, 960, 700]
    assert sole_reach(np.array([me, far]), (530, 540)) == 0
    assert sole_reach(np.array([me, [520, 480, 590, 690]]), (530, 540)) is None  # two people there
    assert sole_reach(np.array([far]), (530, 540)) is None
    assert sole_reach(np.array([me]), (575, 540)) is None  # beside the body
    assert sole_reach(np.array([me]), (530, 660), "dig") == 0 and sole_reach(np.array([me]), (530, 660), "attack") is None
    assert sole_reach(np.array([me]), (530, 420)) is None and in_reach(me, (530, 420))  # too far above the head


def test_ring_only_on_large_players_at_the_ball():
    big, small = (500, 600, 620, 900), (500, 500, 560, 700)  # 300 and 200 px tall in a 1080p frame
    assert ring_sure(big, (560, 640), 1080) and ring_sure(big, (560, 530), 1080)
    assert not ring_sure(big, (560, 500), 1080) and in_reach(big, (560, 500))
    assert not ring_sure(small, (530, 540), 1080)
    assert nearest_person(np.array([small, big]), (600, 640)) == 1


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
    monkeypatch.setattr("theia.who.AUTO_COUNTS", True)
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
                  "image_xy": ["(600, 300)", "(100, 100)"], "time_s": [1.0, 2.0]}).to_csv(sp.out("ball_touches.csv"), index=False)
    pd.DataFrame({"frame": [30, 60], "x1": [580, 580], "y1": [300, 300], "x2": [640, 640], "y2": [480, 480],
                  "conf": [0.9, 0.9]}).to_csv(sp.out("ball_boxes.csv"), index=False)
    pd.DataFrame({"frame": [30, 60], "number": [7, 7], "state": ["confirmed", "unknown"]}).to_csv(sp.out("ball_players.csv"), index=False)
    pd.DataFrame({"frame": [28, 29, 30, 32], "x": [1, 2, 3, 4], "y": [1, 2, 3, 4]}).to_csv(sp.work / "balls_vballnet.csv", index=False)
    s = overlay_state(g, "s1")
    serve, second = s["touches"]
    assert serve == {"f": 30, "label": "serve", "team": "A", "box": [580, 300, 640, 480], "number": 7}
    assert second == {"f": 60, "label": "touch", "team": None, "box": None, "number": None}  # nobody at the ball
    assert s["rallies"][0]["score"] is None
    # an unconfirmed number (and any CSV from before the track vote): the ring stays, without a number
    pd.DataFrame({"frame": [30], "number": [7], "conf": [0.99]}).to_csv(sp.out("ball_players.csv"), index=False)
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


def test_no_point_is_claimed_after_the_last_detected_touch(monkeypatch):
    said = []
    monkeypatch.setattr(cv2, "putText", lambda img, text, *a: said.append(text))
    state = {"w": 1280, "h": 720, "fps": 30, "teams": {"A": "Us", "B": "Them"}, "ball": [], "touches": [],
             "rallies": [{"n": 1, "start_s": 1.0, "end_s": 4.0, "score": {"A": 2, "B": 1}},
                         {"n": 2, "start_s": 4.5, "end_s": 6.0, "score": None}]}

    def shown(second):
        said.clear()
        draw_overlay(np.zeros((720, 1280, 3), np.uint8), dict(state), int(second * 30))
        return said[1:]

    assert shown(2) == ["RALLY LIVE", "Rally 1   Us 2 - 1 Them"]
    assert shown(5) == ["RALLY LIVE", "Rally 2"]  # the next rally takes over, and has no confirmed score
    assert shown(6.5) == ["Rally 2"] and shown(9) == []  # no "POINT", no "BETWEEN RALLIES"


def test_the_sheet_score_needs_a_run_of_what_the_video_says(tmp_path, monkeypatch):
    from theia import fixes
    from theia.sheet import confident

    al = [("match", 0, 0), ("match", 1, 1), ("mismatch", 2, 2), ("match", 3, 3), ("match", 4, 4), ("match", 5, 5),
          ("match", 6, 6), ("match", 8, 7)]  # the last one skips a point: no part of the run
    assert confident(al) == {0, 1, 3, 4, 5, 6} and confident(al, 4) == {3, 4, 5, 6}
    monkeypatch.setenv("THEIA_HOME", str(tmp_path))
    R = pd.DataFrame({"rally": [1, 2], "start_s": [1.0, 20.0], "end_s": [4.0, 22.0], "serving_team": ["A", "A"],
                      "winner": ["A", "A"], "sequence": ["", ""]})
    fixes.save("s", 1.0, {"winner": "B", "source": "sheet"})
    fixes.save("s", 20.0, {"winner": "B"})
    fixes.set_adds("s", [{"start_s": 10.0, "end_s": 12.0, "serving_team": "A", "winner": "A"}])
    assert list(fixes.apply("s", R).winner) == ["B", "A", "B"]
    assert list(fixes.apply("s", R, sheet=False).winner) == ["A", "B"]
