import sys
from types import SimpleNamespace

import numpy as np
import cv2
import pandas as pd

from theia import fixes, who
from theia.court import Court
from theia.who import Tracker, decide, player_touches, tags_by_frame, tracks, trusted_reads, windows


def test_vote_needs_agreement_and_respects_the_roster_not_how_a_number_looks():
    assert decide([(69, 0.9)] * 4)["number"] == 69  # unusual is not wrong
    assert decide([(14, 0.9)] * 3)["state"] == "unknown"  # too few
    assert decide([(14, 0.9)] * 4 + [(4, 0.9)] * 2)["state"] == "unknown"  # the track disagrees with itself
    assert decide([(14, 0.9)] * 4 + [(88, 0.9)] * 2, roster={14, 4})["number"] == 14  # 88 is not on the team


def test_tracker_follows_and_gives_up_when_two_people_are_alike():
    t = Tracker()
    a, b = [0, 0, 100, 200], [300, 0, 400, 200]
    assert t.update(np.array([a, b], float)) == [0, 1]
    assert t.update(np.array([[310, 0, 410, 200], [10, 0, 110, 200]], float)) == [1, 0]
    both = np.array([[150, 0, 250, 200], [160, 0, 260, 200]], float)
    t.live = {0: (np.array([155.0, 0, 255, 200]), 0)}
    assert 0 not in t.update(both)  # who is who: start over instead of guessing


def test_windows_cover_rallies_and_loose_touches():
    R = pd.DataFrame({"start_s": [10.0], "end_s": [12.0]})
    assert windows(R, [330, 900], 30) == [(270, 390), (870, 930)]


def test_only_manual_and_confirmed_numbers_count(tmp_path, monkeypatch):
    monkeypatch.setenv("THEIA_HOME", str(tmp_path))
    pd.DataFrame({"frame": [30, 60, 90], "action": ["serve", "attack", "dig"], "decoded_team": "A",
                  "time_s": [1.0, 2.0, 3.0]}).to_csv(tmp_path / "s_ball_touches.csv", index=False)
    pd.DataFrame({"frame": [30, 60, 90], "number": [7, 8, 9], "state": ["confirmed", "unknown", "confirmed"]}
                 ).to_csv(tmp_path / "s_ball_players.csv", index=False)
    d = trusted_reads(tmp_path, "s")  # reads are only suggestions until their precision is shown
    assert d.number.isna().all() and list(d.guess.dropna()) == [7, 9]
    monkeypatch.setattr(who, "AUTO_COUNTS", True)
    assert list(trusted_reads(tmp_path, "s").number.dropna()) == [7, 9]
    fixes.save_number("s", 61, {"number": 14, "action": "attack", "time_s": 2.0})  # set by hand
    fixes.save_number("s", 90, {"number": None, "action": "dig", "time_s": 3.0})  # "that read is wrong"
    fixes.save_number("s", 200, {"number": 14, "action": "block", "time_s": 6.7})  # touch added by hand
    d = trusted_reads(tmp_path, "s")
    assert list(d.state) == ["confirmed", "manual", "unknown", "manual"]
    assert list(player_touches(d, 14).time_s) == [2.0, 6.7] and player_touches(d, 9).empty
    fixes.save_number("s", 60, None)  # back to automatic
    assert list(trusted_reads(tmp_path, "s").state)[1] == "unknown"


def _people(rows):
    return pd.DataFrame(rows, columns=["frame", "x1", "y1", "x2", "y2", "number", "conf"])


def _track(x, frames, number, height=200, speed=7):
    at = lambda f: x + speed * min(f, 12)  # the last box stays in tracker range across the missed step
    return [[f, at(f), 100, at(f) + 50, 100 + height, number, 0.9] for f in frames]


def test_tags_follow_a_voted_track_and_go_when_it_is_lost():
    rows = _people(_track(0, [0, 3, 6, 9, 15], 7) + _track(400, [0, 3, 6, 9], 8, height=60))
    got = tags_by_frame(tracks(rows), 1000, (), 0, 15)
    assert sorted(got) == list(range(10)) + [15]  # nothing across the missed detection at 12; far player never
    assert got[4] == [([28.0, 100.0, 78.0, 300.0], 7)]  # between the detections at 3 and 6
    assert tags_by_frame(tracks(rows), 1000, {9: "x"}, 0, 15) == {}  # not on the roster


def test_tags_need_enough_reads_and_one_wearer_per_number():
    assert tags_by_frame(tracks(_people(_track(0, [0, 3, 6], 7))), 1000, (), 0, 6) == {}
    twins = _people(_track(0, [0, 3, 6, 9], 7) + _track(400, [0, 3, 6, 9], 7))
    assert all(v == [] for v in tags_by_frame(tracks(twins), 1000, (), 0, 9).values())


def test_tags_skip_the_bench_and_a_vote_with_stray_reads():
    assert tags_by_frame(tracks(_people(_track(0, [0, 3, 6, 9], 7, speed=0))), 1000, (), 0, 9) == {}
    mixed = _track(0, [0, 3, 6, 9], 7) + _track(0, [12, 15], 1)
    assert tags_by_frame(tracks(_people(mixed)), 1000, {7: "x"}, 0, 15) == {}


def test_tag_reads_are_cached(tmp_path, monkeypatch):
    video = tmp_path / "v.avi"
    out = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 30, (64, 64))
    for _ in range(7):
        out.write(np.zeros((64, 64, 3), np.uint8))
    out.release()
    seen = []
    monkeypatch.setattr(who.Tagger, "_people", lambda self, frame: seen.append(1) or [])
    tagger = who.Tagger(tmp_path / "reads.csv")
    assert tagger(video, 30) == {} and len(seen) == 3  # source frames 30, 33, 36
    assert tagger(video, 30) == {} and len(seen) == 3


def _court():
    """A camera straight above: 40 px per metre, the court's corner at (200, 100)."""
    xy = [(0, 0), (18, 0), (18, 9), (0, 9)]
    return Court.from_points([(200 + 40 * x, 100 + 40 * y) for x, y in xy], xy, (1100, 700), k1=0.0)


def _standing(*spots, height=80):
    """Boxes whose feet are at these court positions of _court()."""
    at = [(200 + 40 * x, 100 + 40 * y) for x, y in spots]
    return np.array([[u - 20, v - height, u + 20, v] for u, v in at], float)


def test_only_people_on_or_around_the_court_are_in_play():
    near, far, server, seated, behind = (2, 4), (16, 4), (-3, 4), (9, 12), (25, 4)
    boxes = _standing(near, far, server, seated, behind)
    assert who.in_play(boxes, _court()).tolist() == [True, True, True, False, False]
    assert who.in_play(boxes, None).all()  # no calibration: nobody is left out
    assert who.in_play(np.empty((0, 4)), _court()).shape == (0,)


def test_spectators_are_not_read(tmp_path, monkeypatch):
    video = tmp_path / "v.avi"
    out = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 30, (1100, 700))
    for _ in range(31):
        out.write(np.zeros((700, 1100, 3), np.uint8))
    out.release()
    boxes = _standing((5, 4), (9, 12))  # a player and somebody on the bench

    class Tensor:
        def __init__(self, a):
            self.a = a

        def cpu(self):
            return self

        def numpy(self):
            return self.a

    class Det:
        def __init__(self, _):
            pass

        def predict(self, *a, **k):
            return [SimpleNamespace(boxes=SimpleNamespace(xyxy=Tensor(boxes), conf=Tensor(np.ones(2))))]

    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=Det))
    monkeypatch.setattr(who, "JerseyReader", lambda: SimpleNamespace(read_crop=lambda crop: [(7, 0.9)]))
    touch = lambda i: str((float(boxes[i, 0] + 20), float(boxes[i, 1] + 10)))  # the ball at that person's head
    touches = pd.DataFrame({"frame": [12, 18], "action": "dig", "decoded_team": "A", "image_xy": [touch(0), touch(1)]})
    rallies = pd.DataFrame({"start_s": [0.0], "end_s": [1.0]})
    read = lambda court: who.read_touches(str(video), touches, rallies, 30, court=court, log=lambda m: None)[0]
    assert list(read(None).state) == ["confirmed", "confirmed"]
    assert list(read(_court()).state) == ["confirmed", "unknown"]


def test_tags_skip_people_off_court():
    boxes = [_standing((5 + .5 * i, 12))[0] for i in range(6)]  # large and moving, beside the court
    people = tracks(_people([[3 * i, *b, 7, 0.9] for i, b in enumerate(boxes)]))
    assert tags_by_frame(people, 700, (), 0, 15)  # tagged without a calibration
    assert tags_by_frame(people, 700, (), 0, 15, _court()) == {}
