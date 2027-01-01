import numpy as np
import pandas as pd

from theia.clips import clip_window, rally_signals, rank_rallies


def _rallies(n, **kw):
    return pd.DataFrame({"rally": range(1, n + 1), "start_s": [20.0 * i for i in range(n)],
                         "end_s": [20.0 * i + 10 for i in range(n)], "touches": [3] * n, "winner": ["A"] * n, **kw})


def _score(rallies, frames, labels, teams, dv=None, speed=None, loud=None, **kw):
    touches = pd.DataFrame({"frame": frames, "decoded": labels, "decoded_team": teams})
    cands = pd.DataFrame({"frame": frames, "dv": dv or [0.5] * len(frames)})
    speed = pd.Series([0.02], index=[0]) if speed is None else speed
    loud = np.full(int(200 / 0.05), -40.0) if loud is None else loud
    return rally_signals(rallies, touches, cands, speed, loud, 30, "A", **kw)


def test_loud_fast_kill_ranks_first():
    loud = np.full(int(40 / 0.05), -50.0)
    loud[int(22 / 0.05)] = -10.0
    s = rank_rallies(_score(_rallies(2), [60, 660], ["attack"] * 2, ["A"] * 2, [0.2, 0.9],
                            pd.Series([0.01, 0.05], index=[70, 670]), loud))
    assert list(s.rally) == [2, 1]
    assert abs(s.peak_s[0] - 22.0) < 1e-6 and list(s.kind) == ["point", "point"]


def test_attacks_blocks_and_serves_are_only_points():
    frames = [60, 90,            # 1: kill, the dig behind it fails
              660,               # 2: block
              1206, 1230,        # 3: ace, the reception fails
              1860,              # 4: our attack, then the opponent plays on and errs
              1890, 1920,
              2460, 2490,        # 5: we serve and dig: their error, not an ace
              3060]              # 6: kill, but they won it
    labels = ["attack", "dig", "block", "serve", "reception", "attack", "set", "attack", "serve", "dig", "attack"]
    teams = ["A", "B", "A", "A", "B", "A", "B", "B", "A", "A", "A"]
    s = _score(_rallies(6, winner=["A"] * 5 + ["B"]), frames, labels, teams)
    assert dict(zip(s.rally, s.kind)) == {1: "point", 2: "point", 3: "point"}
    assert dict(zip(s.rally, s.touch)) == {1: "attack", 2: "block", 3: "serve"}
    assert abs(s.prev_s[0] - s.peak_s[0]) < 1e-6  # no touch before the attack in rally 1


def test_a_lone_serve_is_no_moment():
    assert _score(_rallies(1), [60], ["serve"], ["A"]).empty


def test_the_last_touch_counts_when_the_rally_end_is_rounded_down():
    r = _rallies(1, end_s=[2.66])  # the reply at frame 80 is 2.667 s
    assert _score(r, [30, 55, 80], ["serve", "reception", "set"], ["A", "B", "B"]).empty


def test_rejected_and_other_players_points_are_left_out():
    args = (_rallies(2), [60, 660], ["attack"] * 2, ["A"] * 2)
    assert list(_score(*args, reject=[2.0]).rally) == [2]
    assert list(_score(*args, times=[22.3]).rally) == [2]
    assert rank_rallies(_score(*args, times=[])).empty


def test_clip_runs_from_the_build_up_to_the_landing():
    assert clip_window(30.0, 31.5, 29.0) == (27.6, 32.5)  # at least 2.4 s before, 1 s after the rally
    assert clip_window(30.0, 30.0, 26.0) == (26.0, 32.0)  # from the previous touch; the ball still needs to land
    a, b = clip_window(30.0, 34.0, 24.0)
    assert a == 27.6 and b == 35.0  # too long: only the build-up is trimmed, the end is never cut
    assert clip_window(30.0, 30.7, 30.0, serve=True) == (27.6, 37.0)  # a late reception after a serve
    assert clip_window(1.0, 1.0, 1.0)[0] == 0.0


def test_drop_and_beat_found_and_best_moment_lands_on_the_drop():
    from theia.clips import find_drop, plan_reel
    sr = 22050
    t = np.arange(sr * 50) / sr
    song = np.where(t < 25, 0.03 * np.sin(2 * np.pi * 800 * t),
                    0.3 * np.sin(2 * np.pi * 55 * t) * np.exp(-8 * (t % 0.5)))
    d = find_drop(song.astype(np.float32), sr)
    assert abs(d["drop_s"] - 25) < 0.1 and abs(d["beat_s"] - 0.5) < 0.03
    plan, lead = plan_reel(_scored([100.0, 40.0, 10.0]), 0.5, 25.0)  # half-time: 1 s beats
    k = next(i for i, p in enumerate(plan) if p[1] == 100.0)
    assert sum(d for _, _, d in plan[:k]) == lead and plan[k - 1][1] + plan[k - 1][2] == 100.0


def _scored(peaks, ends=None, touch="attack", hype=None):
    n = len(peaks)
    return pd.DataFrame({"hype": np.linspace(1, 0.1, n) if hype is None else hype, "peak_s": peaks,
                         "end_s": peaks if ends is None else ends, "touch": [touch] * n, "set": "s"})


def test_reel_builds_up_to_the_drop_and_cuts_get_faster():
    from theia.clips import plan_reel
    peaks = 100 + 20 * np.arange(12.0)
    plan, lead = plan_reel(_scored(peaks), 0.4, 30.0)  # 150 BPM song: half-time, 0.8 s beats
    ends = np.cumsum([d for _, _, d in plan])
    k = int(np.argmin(abs(ends - lead))) + 1  # the drop segment starts on the best moment
    assert plan[k][1] == 100.0 and ends[-1] <= 45
    hit = [next(p for p in peaks if a < p < a + d) for i, (_, a, d) in enumerate(plan) if i not in (k - 1, k)]
    before = [round((p - a) / 0.8) for p, (_, a, _) in zip(hit, plan[:k - 1] + plan[k + 1:])]
    assert before[:k - 1] == sorted(before[:k - 1], reverse=True) and before[k - 1:] == sorted(before[k - 1:], reverse=True)
    assert max(before) == 3 and min(before[k - 1:]) == 1  # faster after the drop than before
    hype = [1 - 0.9 * (p - 100) / 220 for p in hit]
    assert hype[:k - 1] == sorted(hype[:k - 1]) and hype[k - 1:] == sorted(hype[k - 1:])
    assert max(hype[:k - 1]) < min(hype[k - 1:])


def test_a_hit_well_before_the_rally_end_is_shown_to_the_end_on_the_beat():
    from theia.clips import plan_reel
    plan, lead = plan_reel(_scored([100.0, 200.0], [105.3, 204.2]), 1.0, 30.0)
    for peak, end in ((100.0, 105.3), (200.0, 204.2)):
        a, d = max(((a, d) for _, a, d in plan if a <= peak < a + d), key=lambda p: p[0])
        assert a + d >= end + 1 and (peak - a) % 1.0 == 0 and d % 1.0 == 0  # the hit stays on a beat
    k = next(i for i, p in enumerate(plan) if p[1] == 100.0)
    assert sum(d for _, _, d in plan[:k]) == lead and plan[k][2] == 7.0  # the best one: on the drop, run to its end


def test_a_serve_point_leaves_room_for_a_late_reception_up_to_the_cap():
    from theia.clips import beats_after, plan_reel
    assert beats_after(10.0, 10.7, True, 1.0) == 7  # reception detected early, the rally went on unseen
    assert beats_after(10.0, 15.6, True, 1.0) == 7 and beats_after(10.0, 30.0, False, 1.0) == 8
    assert beats_after(10.0, 10.0, False, 0.8) == 3  # never less than 2 s after a hit
    plan, _ = plan_reel(_scored([50.0], [50.7], "serve"), 1.0, 20.0)
    assert plan[-1] == ("s", 50.0, 7.0)


def test_no_footage_twice_and_the_reel_fits_the_target_and_song():
    from theia.clips import plan_reel
    plan, _ = plan_reel(_scored([100.0, 105.0, 150.0], [105.0, 107.0, 150.0]), 1.0, 30.0)
    assert sum(a <= 105.0 < a + d for _, a, d in plan) == 1  # already inside the better moment's footage
    many = _scored(100 + 30 * np.arange(20.0), 106 + 30 * np.arange(20.0))
    for target, dur in ((30, 999), (60, 999), (60, 55)):
        plan, lead = plan_reel(many, 1.0, 20.0, target, dur)
        total = sum(d for _, _, d in plan)
        spans = sorted((a, a + d) for _, a, d in plan)
        assert total <= target and total - lead <= dur - 20 and lead <= 20
        assert all(x[1] <= y[0] + 1e-6 for x, y in zip(spans, spans[1:]))


def test_only_the_models_block_chips_become_touches():
    from theia.clips import no_block_chips
    state = {"touches": [{"f": 10, "label": "block"}, {"f": 20, "label": "block"}, {"f": 30, "label": "serve"}]}
    touches = pd.DataFrame({"frame": [10, 30], "decoded": ["block", "serve"]})
    assert [t["label"] for t in no_block_chips(state, touches)["touches"]] == ["touch", "block", "serve"]
    assert state["touches"][0]["label"] == "block" and no_block_chips(None, touches) is None


def test_a_loud_serve_is_not_a_kill():
    # rally 1: "attack" right at the rally start (a serve the model got wrong); rally 2: a real one
    loud = np.full(int(40 / 0.05), -40.0)
    loud[int(22.0 / 0.05)] = -15.0  # the spike is 25 dB over the ambient
    s = _score(_rallies(2), [6, 660], ["attack"] * 2, ["A"] * 2, loud=loud)
    assert list(s.rally) == [2] and 24 < s.volume[0] < 26


def test_squeaks_do_not_count_as_impacts():
    import numpy as np

    from theia.clips import hit_loudness_db

    sr = 16000
    t = np.arange(sr * 10) / sr
    ball = np.zeros_like(t)
    ball[5 * sr:5 * sr + 800] = np.sin(2 * np.pi * 400 * t[:800]) * 0.8  # a 50 ms thud at 5 s
    squeak = np.zeros_like(t)
    squeak[5 * sr:5 * sr + 4000] = np.sin(2 * np.pi * 3000 * t[:4000]) * 0.8  # a 250 ms squeak of equal peak level
    w = lambda a: hit_loudness_db(a, sr)[int(5 / 0.05):int(5.2 / 0.05)].max()
    assert w(ball) - w(squeak) > 25


def test_overlaid_cut_keeps_the_sound(tmp_path):
    import shutil
    import subprocess

    import pytest

    from theia.clips import cut

    if not shutil.which("ffmpeg"):
        pytest.skip("needs ffmpeg")
    src, out = tmp_path / "src.mp4", tmp_path / "out.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=black:s=640x360:r=30:d=3", "-f", "lavfi", "-i",
                    "sine=d=3", "-shortest", str(src)], check=True)
    state = {"w": 640, "h": 360, "fps": 30, "teams": {"A": "Us", "B": "Them"}, "ball": [], "touches": [], "rallies": []}
    cut(str(src), 1.0, 2.0, out, state=state)
    kinds = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(out)],
                           capture_output=True, text=True, check=True).stdout.split()
    assert sorted(kinds) == ["audio", "video"]
