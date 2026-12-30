import json

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from theia.court import KEYPOINTS, Court, _distort, in_bounds, side_of


def test_homography_roundtrip(tmp_path):
    # a perspective-ish quad, like a camera behind the A endline
    image = [(300, 900), (1620, 900), (1250, 300), (670, 300)]
    court = Court.from_points(image, [(0, 0), (0, 9), (18, 9), (18, 0)])
    assert court.reprojection_error() < 1e-6
    pts = np.array([[9, 4.5], [3, 1], [17, 8]])
    assert np.allclose(court.to_court(court.to_image(pts)), pts)

    court.save(tmp_path / "c.json")
    assert np.allclose(Court.load(tmp_path / "c.json").H, court.H)


def test_sides_and_bounds():
    assert side_of(4) == "A" and side_of(13) == "B"
    assert in_bounds(18.03, 4, tol=0.05) and not in_bounds(18.2, 4, tol=0.05)


def test_lens_distortion_is_fitted():
    # ground truth: a court seen through a barrel-distorting wide lens (k1 < 0)
    truth = Court.from_points([(300, 900), (1620, 900), (1250, 300), (670, 300)],
                              [(0, 0), (0, 9), (18, 9), (18, 0)], k1=-0.15)
    court_pts = np.array([[0, 0], [0, 9], [18, 9], [18, 0], [9, 0], [9, 9], [6, 0], [6, 9], [12, 0], [12, 9]], float)
    fitted = Court.from_points(truth.to_image(court_pts), court_pts)
    assert abs(fitted.k1 + 0.15) < 0.01
    assert fitted.reprojection_error() < 0.02


def test_merge_keeps_numbered_players_and_separates_track_ids():
    import pandas as pd
    from theia.stats import COLUMNS, merge_stats

    def seg(players):
        df = pd.DataFrame(0, index=range(len(players)), columns=COLUMNS)
        df["player"], df["team"] = players, [p[0] for p in players]
        df["kills"] = 1
        return df

    m = merge_stats([seg(["A#7", "A-t3"]), seg(["A#7", "A-t3"])]).set_index("player")
    assert m.loc["A#7", "kills"] == 2
    assert m.loc["A-t3@1", "kills"] == 1 and m.loc["A-t3@2", "kills"] == 1
    assert m.loc["TEAM A", "kills"] == 4


def _camera(eye, target=(9.0, 4.5), f=1100.0, size=(1920, 1080)):
    """Court (x, y) -> pixel for a pinhole camera at eye = (x, y, height) looking at a floor point.
    World z points down (x, y as in the court frame, right-handed), so the height is negated."""
    C = np.array([eye[0], eye[1], -eye[2]], float)
    fwd = np.array([target[0], target[1], 0.0]) - C
    fwd /= np.linalg.norm(fwd)
    right = np.cross([0, 0, 1.0], fwd)
    right /= np.linalg.norm(right)
    R = np.array([right, np.cross(fwd, right), fwd])

    def project(pts):
        p = (np.c_[pts, np.zeros(len(pts))] - C) @ R.T
        return p[:, :2] / p[:, 2:] * f + np.array(size) / 2

    return project


CAMERAS = {"endline": (-6.0, 4.5, 5.0), "corner": (-4.0, -4.0, 4.0), "side": (9.0, 22.0, 6.0), "other side": (8.0, -13.0, 5.0)}


@pytest.mark.parametrize("eye", CAMERAS.values(), ids=CAMERAS)
def test_any_camera_position_round_trips(eye):
    project = _camera(eye)
    crt = np.array([k[2] for k in KEYPOINTS])
    img = project(crt) + np.random.default_rng(0).normal(0, 0.5, (len(crt), 2))  # half a pixel of click noise
    court = Court.from_points(img, crt)
    probe = np.array([[x, y] for x in (0, 4.5, 9, 13.5, 18) for y in (0, 4.5, 9)], float)
    assert np.linalg.norm(court.to_court(project(probe)) - probe, axis=1).max() < 0.1
    assert not court.mirrored()
    assert Court.from_points(img, crt * [1, -1] + [0, 9]).mirrored()  # sidelines swapped


@pytest.mark.parametrize("eye", CAMERAS.values(), ids=CAMERAS)
def test_a_point_on_the_endline_pins_down_the_lens(eye, tmp_path):
    project = _camera(eye, f=900.0)
    lens = lambda p: _distort(project(np.asarray(p, float)), (1920, 1080), -0.2)
    crt = np.array(SIX + [(6, 0), (6, 9)], float)
    court = Court.from_points(lens(crt), crt, line_points=[(*lens([[0, 4.0]])[0], 0.0)])
    assert abs(court.k1 + 0.2) < 0.01 and court.reprojection_error() < 0.02
    probe = np.array([[0, 2], [0, 4.5], [0, 7], [9, 4.5], [18, 4.5]], float)
    assert np.linalg.norm(court.to_court(lens(probe)) - probe, axis=1).max() < 0.1
    court.save(tmp_path / "c.json")
    assert np.allclose(Court.load(tmp_path / "c.json").H, court.H)


def test_lines_behind_the_camera_are_not_drawn():
    project = _camera((3.0, 11.0, 3.0), target=(14.0, 3.0))  # at the sideline, part of the court behind it
    crt = np.array([[9, 0], [9, 9], [18, 0], [18, 9], [12, 0], [12, 9]], float)
    court = Court.from_points(project(crt), crt, k1=0.0)
    pts = np.vstack(court.lines_image())
    back = court.to_court(pts)
    assert np.allclose(project(back), pts, atol=0.5)  # every drawn pixel really is that floor point
    assert np.abs(pts).max() < 1e4


@pytest.fixture
def web_client(tmp_path, monkeypatch):
    monkeypatch.setenv("THEIA_HOME", str(tmp_path))
    from theia import auth, web

    video = tmp_path / "game.mp4"  # named to collide with game.json if the calibration name had no prefix
    out = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (1920, 1080))
    for _ in range(3):
        out.write(np.zeros((1080, 1920, 3), np.uint8))
    out.release()
    web.register(video, "game")
    auth.bootstrap()
    c = TestClient(web.app, follow_redirects=False, headers={"X-Theia": "1"})
    c.get("/l/" + (tmp_path / "data" / "admin_login.txt").read_text().strip().rsplit("/", 1)[1])
    return c, web


def _body(crt, save, eye=CAMERAS["side"]):
    return {"save": save, "points": [{"court": list(c), "image": i.tolist()} for c, i in zip(crt, _camera(eye)(np.array(crt)))]}


SIX = [(0, 0), (0, 9), (18, 0), (18, 9), (9, 0), (9, 9)]


def test_calibration_endpoints(web_client):
    c, web = web_client
    info = c.get("/api/calib/game").json()
    assert (info["width"], info["height"], info["saved"]) == (1920, 1080, None) and len(info["keypoints"]) == 12
    assert c.get("/api/calib/game/frame?t=0").headers["content-type"] == "image/jpeg"
    assert c.get("/api/calib/nope").status_code == 404
    assert c.get("/static/calibrate.js").status_code == 200

    # as the page sends it: a JSON string without a Content-Type header
    preview = c.post("/api/calib/game", content=json.dumps(_body(SIX, False))).json()
    assert c.post("/api/calib/game", content="nope").status_code == 400
    assert preview["error_m"] < 0.01 and preview["lines"] and web.game().set_config("game")["court"] is None

    bad = _body(SIX, True)
    bad["points"][0]["image"] = [bad["points"][0]["image"][0] + 300, bad["points"][0]["image"][1]]
    r = c.post("/api/calib/game", json=bad)
    assert r.status_code == 400 and "above 0.4" in r.json()["detail"]
    swapped = _body(SIX, True)
    for p in swapped["points"]:
        p["court"][1] = 9 - p["court"][1]
    assert "mirrored" in c.post("/api/calib/game", json=swapped).json()["detail"]
    one_line = _body([(0, 0), (9, 0), (18, 0), (0, 9)], True)
    assert c.post("/api/calib/game", json=one_line).status_code == 400
    assert c.post("/api/calib/game", json={"points": [1, 2]}).status_code == 400
    assert web.game().set_config("game")["court"] is None

    body = _body(SIX, True)
    body["points"].append({"court": [0, None], "image": _camera(CAMERAS["side"])(np.array([[0, 4.5]]))[0].tolist()})
    assert c.post("/api/calib/game", json=body).json()["name"] == "court_game"
    g = web.game()
    assert g.set_config("game")["court"] == "court_game" and Court.load(g.calib("court_game")).reprojection_error() < 0.01
    assert "game" in g.sets()  # game.json survived
    assert len(c.get("/api/calib/game").json()["saved"]["points"]) == 7


def test_calibration_needs_the_same_access_as_other_writes(web_client):
    c, web = web_client
    body = _body(SIX, True)
    anon = TestClient(web.app, follow_redirects=False, headers={"X-Theia": "1"})
    assert anon.post("/api/calib/game", json=body).status_code == 401
    assert anon.get("/api/calib/game/frame").status_code == 401
    assert c.post("/api/calib/game", json=body, headers={"X-Theia": ""}).status_code == 403
    pid = c.post("/api/players", json={"name": "P"}).json()["id"]
    url = c.post("/api/users", json={"name": "P", "role": "player", "player_id": pid}).json()["login_url"]
    player = TestClient(web.app, follow_redirects=False, headers={"X-Theia": "1"})
    player.get("/l/" + url.rsplit("/", 1)[1])
    assert player.post("/api/calib/game", json=body).status_code == 403
    assert player.get("/api/calib/game/frame").status_code == 403
    assert web.game().set_config("game")["court"] is None
