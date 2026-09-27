"""Referee's whistle marks rally start/end; detecting it gives boundaries even when
the ball/players are occluded on camera."""
from __future__ import annotations

import csv
import subprocess
from pathlib import Path

import numpy as np

from .settings import Settings

DEFAULT_SR = 16000
_WIN = 1024
_HOP = 256
_MERGE_GAP_S = 0.05
_BAND_ENERGY_SHARE = 0.3
_SILENCE_FLOOR_DB = 50.0  # frames this far below the file's loudest frame are treated as silence


def extract_audio(video: str | Path, start_s: float, end_s: float | None, sr: int = DEFAULT_SR) -> np.ndarray:
    """Mono float32 samples in [-1, 1], decoded straight from the video with ffmpeg."""
    cmd = ["ffmpeg", "-ss", str(start_s)]
    if end_s is not None:
        cmd += ["-t", str(end_s - start_s)]
    cmd += ["-i", str(video), "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.decode(errors="replace"))
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def _stft_mag(audio: np.ndarray, win: int, hop: int) -> np.ndarray:
    """(n_frames, win//2+1) magnitude spectrogram, Hann-windowed."""
    n = len(audio)
    if n < win:
        audio = np.pad(audio, (0, win - n))
        n = win
    n_frames = 1 + (n - win) // hop
    window = np.hanning(win)
    idx = np.arange(win)[None, :] + hop * np.arange(n_frames)[:, None]
    frames = audio[idx] * window
    return np.abs(np.fft.rfft(frames, axis=1))


def _merge_frames(mask: np.ndarray, frame_t: np.ndarray, hop_s: float, max_gap_s: float) -> list[tuple[float, float]]:
    """Group true frames into (start, end) runs, bridging gaps up to max_gap_s."""
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return []
    max_gap_frames = max(1, round(max_gap_s / hop_s))
    groups = [[idx[0]]]
    for i in idx[1:]:
        if i - groups[-1][-1] <= max_gap_frames:
            groups[-1].append(i)
        else:
            groups.append([i])
    return [(max(0.0, frame_t[g[0]] - hop_s / 2), frame_t[g[-1]] + hop_s / 2) for g in groups]


def detect_whistles(audio: np.ndarray, sr: int, s: Settings) -> list[tuple[float, float]]:
    """Whistle (start_s, end_s) events, relative to the start of `audio`, sorted."""
    mag = _stft_mag(audio, _WIN, _HOP)
    eps = 1e-8
    db = 20 * np.log10(mag + eps)
    freqs = np.fft.rfftfreq(_WIN, 1 / sr)
    band = (freqs >= s.whistle_band_lo_hz) & (freqs <= s.whistle_band_hi_hz)

    band_db = db[:, band]
    peak_db = band_db.max(axis=1)  # tonal peak inside the band; the FM warble stays within it
    median_db = np.median(band_db, axis=1)
    band_energy = (mag[:, band] ** 2).sum(axis=1)
    total_energy = (mag**2).sum(axis=1) + eps
    energy_share = band_energy / total_energy
    frame_peak_db = db.max(axis=1)
    floor = frame_peak_db.max() - _SILENCE_FLOOR_DB

    is_whistle = (
        ((peak_db - median_db) >= s.whistle_min_db)
        & (energy_share >= _BAND_ENERGY_SHARE)
        & (frame_peak_db >= floor)
    )

    hop_s = _HOP / sr
    frame_t = np.arange(len(is_whistle)) * hop_s + (_WIN / 2) / sr
    events = _merge_frames(is_whistle, frame_t, hop_s, _MERGE_GAP_S)
    events = [(a, b) for a, b in events if s.whistle_min_s <= (b - a) <= s.whistle_max_s]
    return sorted(events)


def _write_csv(path: Path, events: list[tuple[float, float]]) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["start_s", "end_s"])
        writer.writerows(events)


def _read_csv(path: Path) -> list[tuple[float, float]]:
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    return [(float(a), float(b)) for a, b in rows[1:]]


def whistles_for_video(
    video: str | Path, start_s: float, end_s: float | None, s: Settings, cache: Path | None = None
) -> list[tuple[float, float]]:
    """Whistle events in absolute video time. Cached to a CSV so re-runs skip ffmpeg + STFT."""
    if cache is not None and Path(cache).exists():
        return _read_csv(Path(cache))
    audio = extract_audio(video, start_s, end_s, DEFAULT_SR)
    events = [(start_s + a, start_s + b) for a, b in detect_whistles(audio, DEFAULT_SR, s)]
    if cache is not None:
        _write_csv(Path(cache), events)
    return events
