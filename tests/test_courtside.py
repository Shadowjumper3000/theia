import numpy as np
import pandas as pd
import pytest

from theia.actions import TOUCHES, decode_rally, decode_touches
from theia.ball3d import Camera
from theia.court import Court
from theia.courtside import BALL_M, CROP, MAX_W, SERVE_P, CourtSides, MovedSides, ball_diameter, feet_hidden

FOCAL = 1200.0
CORNERS = [[0, 0], [0, 9], [18, 0], [18, 9]]


def camera(eye, look=(9, 4.5, 0)):
    """A made-up pinhole camera at `eye` (court metres, height up) looking at `look`."""
    eye, z = np.array(eye, float), np.subtract(look, eye).astype(float)
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    # court x, y, height is left-handed (y runs down seen from above), so picture-right is this way round
    x = -x / np.linalg.norm(x)
    R = np.stack([x, np.cross(x, z) if np.cross(x, z)[2] < 0 else np.cross(z, x), z])
    K = np.array([[FOCAL, 0, 960], [0, FOCAL, 540], [0, 0, 1.0]])
    return Camera(K=K, Rt=np.c_[R, -R @ eye], k1=0.0, image_size=(1920, 1080))


END, OTHER_END, CORNER = (-6, 4.5, 5), (24, 4.5, 5), (-4, 12, 4)


def calibrated(cam):
    return Court.from_points(cam.project([[x, y, 0] for x, y in CORNERS]), CORNERS, k1=0.0)


def sides(eye=END, balls=None, people=None, diameters=None):
    cam = camera(eye)
    s = CourtSides("no-video.mp4", calibrated(cam), pd.DataFrame(balls or [], columns=["frame", "x", "y"]), 30.0,
                   "/nonexistent")
    s.people, s.sizes = people or {}, diameters or {}
    return s


def seen_from(eye, ball):
    """(ball row, {frame: apparent diameter}) of a ball at `ball` in court metres."""
    cam = camera(eye)
    u, v = cam.project([ball])[0]
    return [[100, u, v]], {100: FOCAL * BALL_M / np.linalg.norm(np.subtract(ball, eye))}


def test_size_of_the_ball_places_it_from_any_camera_position():
    for eye in (END, OTHER_END, CORNER):
        for x in (3.0, 15.0):
            ball = (x, 6.0, 3.0)
            balls, d = seen_from(eye, ball)
            s = sides(eye, balls, diameters=d)
            assert np.allclose(s.ball_point(100), ball, atol=0.5)
            near_half = (x < 9) == (eye[0] < 9)
            side, sure = s.touch(100)
            assert side == float(near_half) and sure == MAX_W


def test_unsure_at_the_net_and_without_a_ball():
    balls, d = seen_from(END, (9.2, 4.5, 3.0))
    assert sides(balls=balls, diameters=d).touch(100)[1] < 0.2
    assert sides(balls=balls, diameters={100: np.nan}).touch(100) == (0.5, 0.0)
    assert sides().touch(100) == (0.5, 0.0)


def test_ball_diameter_from_a_moving_disc():
    import cv2

    def window(k, g):
        img = np.full((2 * CROP, 2 * CROP, 3), 90, np.uint8)
        cv2.circle(img, (CROP + 25 * (g - k), CROP), 9, (0, 220, 255), -1)  # 25 px a frame: gone from the middle
        return img.astype(np.int16)

    assert abs(ball_diameter(window, [-2, 0, 2]) - 19) <= 2
    assert ball_diameter(lambda k, g: window(0, 0), [0]) is None  # nothing moves


def test_measures_the_ball_in_the_frames_around_the_touch():
    import cv2

    def frame(g):
        img = np.full((1080, 1920, 3), 90, np.uint8)
        cv2.circle(img, (960 + 25 * (g - 100), 540), 9, (0, 220, 255), -1)
        return img

    s = sides(balls=[[g, 960 + 25 * (g - 100), 540] for g in range(80, 121)])
    s._frames = lambda first, count: [frame(g) for g in range(first, first + count)]
    s._append = lambda *a: None
    assert abs(s.diameter(100) - 19) <= 2


def person(cam, x, y=4.5):
    u, v = cam.project([[x, y, 0]])[0]
    return np.array([u - 30, v - 150, u + 30, v])


def test_server_behind_a_baseline_names_the_side():
    cam = camera(END)
    for x, p in ((-1.0, SERVE_P), (19.5, 1 - SERVE_P), (4.0, None)):
        box = person(cam, x)
        ball = [(box[0] + box[2]) / 2, box[1] + 10]
        s = sides(balls=[[f, *ball] for f in range(200)], people={f: np.array([box]) for f in range(200)})
        assert s.serve(120) == p
        assert s.serve(120, after_frame=120) is None  # that was still the rally before


def test_hidden_feet():
    front = np.array([900.0, 500, 1000, 900])
    behind = np.array([920.0, 300, 980, 600])
    assert feet_hidden(np.array([behind, front]), 0) and not feet_hidden(np.array([behind, front]), 1)


def test_serve_side_decides_a_rally_whose_serve_was_missed():
    probs = np.full((2, len(TOUCHES)), 0.01)
    probs[0, TOUCHES.index("reception")] = probs[1, TOUCHES.index("set")] = 0.9
    p_a = np.array([0.5, 0.5])  # position says nothing about the touches
    acts, teams = decode_rally(probs, p_a, serve_a=SERVE_P)
    assert acts == ["reception", "set"] and teams == ["B", "B"]
    assert decode_rally(probs, p_a, serve_a=1 - SERVE_P)[1] == ["A", "A"]


class _Court:
    def __init__(self, side, sure):
        self.cue = (side, sure)

    def touch(self, frame):
        return self.cue

    def serve(self, first, after):
        return None


def test_court_cue_replaces_the_team_only_as_far_as_it_is_sure():
    pred = pd.DataFrame({"frame": [0], "p_touch": 0.9, "p_a": 0.99, "action": "serve", "p_serve": 0.9})
    probs = np.full((1, len(TOUCHES)), 0.01)
    probs[0, TOUCHES.index("serve")] = 0.9
    plain = decode_touches(pred, probs, 30.0)
    pd.testing.assert_frame_equal(plain, decode_touches(pred, probs, 30.0, court=None))
    pd.testing.assert_frame_equal(plain, decode_touches(pred, probs, 30.0, court=_Court(0.5, 0.0)))
    far = decode_touches(pred, probs, 30.0, court=_Court(0.0, 0.95))
    assert plain.decoded_team.iloc[0] == "A" and far.decoded_team.iloc[0] == "B"
    assert np.allclose(far.p_a, 0.05 * 0.99)


def test_a_camera_moved_during_a_set_takes_the_calibration_in_force(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from theia.who import court_name, courts_of

    spec = [[0, "before"], [600, "after"]]
    assert court_name(spec) == court_name(spec, 599.9) == "before"
    assert court_name(spec, 600) == "after"
    assert court_name("only", 9999) == "only"
    for name, corners in (("before", 0), ("after", 100)):
        Court.from_points([[corners, 0], [900, 0], [0, 500], [900, 500]], CORNERS, k1=0.0).save(tmp_path / f"{name}.json")
    game = SimpleNamespace(set_config=lambda sid: {"court": spec}, calib=lambda name: tmp_path / f"{name}.json")
    courts = courts_of(game, "set1", 30.0)
    assert courts(30 * 600 - 1).image_points[0][0] == 0
    assert courts(30 * 600).image_points[0][0] == 100
    (tmp_path / "after.json").rename(tmp_path / "gone.json")
    with pytest.raises(SystemExit):  # never a neighbouring position by accident
        courts_of(game, "set1", 30.0)


def test_each_frame_goes_to_the_sides_of_its_position():
    part = lambda tag: type("S", (), {"touch": lambda s, f: (tag, 1.0), "serve": lambda s, f, a=-1: tag,
                                      "close": lambda s: None})()
    moved = MovedSides([(0, part(0.0)), (100, part(1.0))])
    assert [moved.touch(99)[0], moved.touch(100)[0], moved.serve(99), moved.serve(100)] == [0.0, 1.0, 0.0, 1.0]
    moved.close()
