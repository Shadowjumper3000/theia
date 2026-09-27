"""Whistle detection on synthetic audio (no ffmpeg, no real video)."""
from __future__ import annotations

import numpy as np
import pytest

from theia.audio import detect_whistles, whistles_for_video
from theia.settings import Settings

SR = 16000


def make_whistle(duration_s: float, sr: int = SR, carrier: float = 3000.0, dev: float = 200.0,
                  mod_rate: float = 30.0, amp: float = 0.6) -> np.ndarray:
    """Pea-whistle-like burst: an FM warble around `carrier`, ramped to avoid click artifacts."""
    n = int(round(duration_s * sr))
    t = np.arange(n) / sr
    inst_freq = carrier + dev * np.sin(2 * np.pi * mod_rate * t)
    phase = 2 * np.pi * np.cumsum(inst_freq) / sr
    sig = amp * np.sin(phase)
    ramp = min(n // 2, int(0.003 * sr))
    if ramp > 0:
        env = np.ones(n)
        env[:ramp] = np.linspace(0, 1, ramp)
        env[-ramp:] = np.linspace(1, 0, ramp)
        sig *= env
    return sig.astype(np.float32)


def make_noise(duration_s: float, sr: int = SR, amp: float = 0.05, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (amp * rng.standard_normal(int(round(duration_s * sr)))).astype(np.float32)


def make_voice(duration_s: float, sr: int = SR, fundamental: float = 180.0, n_harmonics: int = 10,
               seed: int = 1) -> np.ndarray:
    """Harmonic stack with syllable-like amplitude modulation, roughly like speech/crowd noise."""
    n = int(round(duration_s * sr))
    t = np.arange(n) / sr
    sig = np.zeros(n)
    for k in range(1, n_harmonics + 1):
        sig += (1.0 / k) * np.sin(2 * np.pi * fundamental * k * t)
    syllable_rate = 5.0  # Hz, amplitude envelope like spoken syllables
    envelope = 0.5 + 0.5 * np.sin(2 * np.pi * syllable_rate * t)
    sig *= envelope
    sig = 0.3 * sig / np.max(np.abs(sig))
    return sig.astype(np.float32) + make_noise(duration_s, sr, amp=0.05, seed=seed)


def test_detects_three_whistle_bursts():
    dur = 10.0
    audio = make_noise(dur, amp=0.05)
    bursts = [(1.0, 0.4), (4.0, 0.8), (7.5, 0.25)]
    for t0, d in bursts:
        w = make_whistle(d)
        i0 = int(round(t0 * SR))
        audio[i0:i0 + len(w)] += w

    events = detect_whistles(audio, SR, Settings())
    assert len(events) == 3
    for (a, b), (t0, d) in zip(events, bursts):
        assert a == pytest.approx(t0, abs=0.06)
        assert b == pytest.approx(t0 + d, abs=0.06)


def test_noise_only_has_no_whistles():
    audio = make_noise(5.0, amp=0.08)
    assert detect_whistles(audio, SR, Settings()) == []


def test_voice_like_signal_has_no_whistles():
    audio = make_voice(5.0)
    assert detect_whistles(audio, SR, Settings()) == []


def test_too_short_burst_is_ignored():
    audio = make_noise(2.0, amp=0.05)
    w = make_whistle(0.05)  # below whistle_min_s
    i0 = int(round(1.0 * SR))
    audio[i0:i0 + len(w)] += w
    assert detect_whistles(audio, SR, Settings()) == []


def test_whistles_for_video_caches_to_csv(tmp_path, monkeypatch):
    calls = []

    def fake_extract_audio(video, start_s, end_s, sr=16000):
        calls.append((video, start_s, end_s))
        audio = make_noise(3.0, amp=0.05)
        w = make_whistle(0.3)
        i0 = int(round(1.0 * SR))
        audio[i0:i0 + len(w)] += w
        return audio

    monkeypatch.setattr("theia.audio.extract_audio", fake_extract_audio)

    cache = tmp_path / "whistles.csv"
    s = Settings()
    events = whistles_for_video("fake.mp4", 10.0, 13.0, s, cache=cache)
    assert len(calls) == 1
    assert cache.exists()
    assert len(events) == 1
    assert events[0][0] == pytest.approx(11.0, abs=0.06)

    # second call must hit the cache, not ffmpeg/extract_audio again
    events2 = whistles_for_video("fake.mp4", 10.0, 13.0, s, cache=cache)
    assert len(calls) == 1
    assert len(events2) == len(events)
    for (a1, b1), (a2, b2) in zip(events, events2):
        assert a1 == pytest.approx(a2, abs=1e-6)
        assert b1 == pytest.approx(b2, abs=1e-6)
