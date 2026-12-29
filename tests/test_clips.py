import numpy as np
import pandas as pd

from theia.clips import clip_window, score_rallies


def test_loud_fast_rally_with_a_spike_ranks_first():
    fps = 30
    rallies = pd.DataFrame({"rally": [1, 2], "start_s": [0.0, 20.0], "end_s": [10.0, 30.0], "touches": [3, 3]})
    touches = pd.DataFrame({"frame": [60, 660], "decoded": ["attack", "attack"], "decoded_team": ["A", "A"]})
    cands = pd.DataFrame({"frame": [60, 660], "dv": [0.2, 0.9]})
    speed = pd.Series([0.01, 0.05], index=[100, 700])
    loud = np.full(int(40 / 0.05), -50.0)
    loud[int(25 / 0.05)] = -10.0
    s = score_rallies(rallies, touches, cands, speed, loud, fps)
    assert list(s.rally) == [2, 1]
    assert abs(s.peak_s[0] - 660 / fps) < 1e-6  # the attack, not the fastest ball


def test_clip_is_short_and_centred_on_the_hit():
    a, b = clip_window(30)
    assert abs(b - a - 4.0) < 1e-9 and abs(a - 27.6) < 1e-9
    assert clip_window(1.0)[0] == 0.0


def test_drop_and_beat_found_and_best_moment_lands_on_the_drop():
    from theia.clips import find_drop, plan_reel
    sr = 22050
    t = np.arange(sr * 50) / sr
    song = np.where(t < 25, 0.03 * np.sin(2 * np.pi * 800 * t),
                    0.3 * np.sin(2 * np.pi * 55 * t) * np.exp(-8 * (t % 0.5)))
    d = find_drop(song.astype(np.float32), sr)
    assert abs(d["drop_s"] - 25) < 0.1 and abs(d["beat_s"] - 0.5) < 0.03
    scored = pd.DataFrame({"hype": [1.0, 0.5, 0.2], "peak_s": [100.0, 40.0, 10.0], "spike_s": [np.nan] * 3})
    plan, lead = plan_reel(scored.assign(set="s1"), 0.5, 25.0)
    assert plan[-2][1] + plan[-2][2] == plan[-1][1] == 100.0  # impact is where the drop segment starts (no moments left for after it)


def test_only_the_chosen_teams_spikes_and_wins_count():
    fps = 30
    n = 5
    rallies = pd.DataFrame({"rally": range(1, n + 1), "start_s": [20.0 * i for i in range(n)],
                            "end_s": [20.0 * i + 10 for i in range(n)], "touches": [4] * n,
                            "winner": ["B", "A", "A", "A", "A"]})
    touches = pd.DataFrame({"frame": [int(20 * i * fps) + 60 for i in range(n)], "decoded": ["attack"] * n,
                            "decoded_team": ["B", "A", "A", "B", "A"]})
    cands = pd.DataFrame({"frame": touches.frame, "dv": [0.9, 0.2, 0.3, 0.9, 0.4]})
    s = score_rallies(rallies, touches, cands, pd.Series([0.02] * n, index=[int(20 * i * fps) + 90 for i in range(n)]),
                      np.full(int(100 / 0.05), -40.0), fps)
    assert 1 not in set(s.rally)  # B won it
    assert 4 not in set(s.rally)  # B's attack is not A's spike, and a speed guess never competes with real attacks
    assert s.rally[0] == 5  # A's hardest attack ranks first


def test_reel_builds_up_to_the_drop_and_cuts_get_faster():
    from theia.clips import plan_reel
    h = np.linspace(1, 0.1, 12)
    scored = pd.DataFrame({"hype": h, "peak_s": 100 + 20 * np.arange(12.0), "spike_s": [np.nan] * 12, "set": "s"})
    plan, lead = plan_reel(scored, 0.4, 30.0)  # 150 BPM song: half-time, 0.8 s beats
    ends = np.cumsum([d for _, _, d in plan])
    k = int(np.argmin(abs(ends - lead))) + 1  # the drop segment starts on the best moment
    assert plan[k][1] == 100.0
    nb = [round(d / 0.8) for _, _, d in plan]
    assert nb[:k - 1] == sorted(nb[:k - 1], reverse=True) and nb[k + 1:] == sorted(nb[k + 1:], reverse=True)
    assert min(nb[k + 1:]) == 3 and max(nb) == 5  # faster after the drop than before
    impact = lambda i: plan[i][1] + (nb[i] - 2) * 0.8
    hype = lambda i: h[round((impact(i) - 100) / 20)]
    pre, post = [hype(i) for i in range(k - 1)], [hype(i) for i in range(k + 1, len(plan))]
    assert pre == sorted(pre) and post == sorted(post) and max(pre) < min(post)


def test_a_loud_serve_is_not_a_spike_but_a_loud_hard_attack_is():
    fps = 30
    rallies = pd.DataFrame({"rally": [1, 2], "start_s": [0.0, 20.0], "end_s": [10.0, 30.0], "touches": [3, 3]})
    # rally 1: "attack" right at the rally start (a serve the model got wrong); rally 2: a real one
    touches = pd.DataFrame({"frame": [6, 660], "decoded": ["attack"] * 2, "decoded_team": ["A"] * 2})
    cands = pd.DataFrame({"frame": [6, 660], "dv": [0.9, 0.5]})
    loud = np.full(int(40 / 0.05), -40.0)
    loud[int(0.2 / 0.05)] = -5.0  # the serve is the loudest sound
    loud[int(22.0 / 0.05)] = -15.0  # the spike is 25 dB over the ambient
    s = score_rallies(rallies, touches, cands, pd.Series([0.05], index=[670]), loud, fps)
    top = s.iloc[0]
    assert top.rally == 2 and abs(top.peak_s - 22.0) < 1e-6 and 24 < top.volume < 26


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
