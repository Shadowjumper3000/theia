"""Hype clips: find the chosen team's points in what `theia actions` detected, rank them by
how loud, fast and violent they are, and cut the best ones from the source video.

Per point (see rally_signals), four signals, each turned into a percentile
across the match (so no absolute thresholds depend on the camera or the microphone): impact
volume above the ambient level, ball speed after the hit, speed change at the hit, rally length.
"""
from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

WEIGHTS = {"volume": 0.25, "speed": 0.25, "spike": 0.25, "length": 0.1}
POINT_BONUS = 0.15  # every ranked moment is a point, so this only shifts `hype`; the order is the percentiles
_WIN_S = 0.05


def loudness_db(audio: np.ndarray, sr: int) -> np.ndarray:
    """RMS level in dB per 50 ms window."""
    n = int(sr * _WIN_S)
    w = audio[: len(audio) // n * n].reshape(-1, n)
    return 20 * np.log10(np.sqrt((w ** 2).mean(1)) + 1e-6)


def hit_loudness_db(audio: np.ndarray, sr: int) -> np.ndarray:
    """Level per 50 ms in the band where a ball hit lives (100-1000 Hz): shoe squeaks (1-4 kHz, sustained) and the
    referee's whistle fall outside it, so they do not pass for impacts."""
    from scipy.signal import butter, sosfilt

    return loudness_db(sosfilt(butter(4, [100, 1000], "band", fs=sr, output="sos"), audio), sr)


def ball_speed(balls: pd.DataFrame, fps: float, frame_h: int) -> pd.Series:
    """Ball speed per frame in frame heights per frame, from consecutive-frame detections.
    A 3-frame median drops one-frame detector jumps, which would otherwise be the "fastest" moment."""
    b = balls.groupby("frame")[["x", "y"]].first()
    d = b.diff()
    gap = b.index.to_series().diff()
    # a gap means a missed detection: only trust steps of at most 3 frames
    v = np.hypot(d.x, d.y) / frame_h / gap.clip(lower=1)
    return v[gap <= 3].dropna().rolling(3, center=True, min_periods=1).median()


def _other(team: str) -> str:
    return "B" if team == "A" else "A"


# No "kill", "ace" or "block" is claimed: missed touches mean the last seen attack, serve or block is often not what
# ended the point. Team and winner hold, so the moment stays, as a "point".
_POINT_TOUCHES = ("attack", "block", "serve")
_COLUMNS = ["rally", "start_s", "end_s", "touches", "volume", "speed", "spike", "length", "spike_s", "peak_s", "prev_s", "kind", "touch"]


def point_touch(t: pd.DataFrame, team: str, start_s: float, fps: float):
    """The touch that made `team`'s point in a rally it won (`t`: the rally's touches in frame order), or None when
    the point was the opponent's error. It is `team`'s last touch, an attack, a block or a serve, and the
    opponent gets at most one more touch that is no block (the failed dig or reception; a serve needs it)."""
    own = t[t.decoded_team == team]
    if own.empty:
        return None
    x = next(own.tail(1).itertuples())
    after = t[t.frame > x.frame]
    if x.decoded not in _POINT_TOUCHES or (after.decoded != "block").sum() > 1:
        return None
    # a serve point: the team did nothing but serve and the failed reception was seen. A lone serve is no evidence:
    # it is often a long rally whose later touches the detector missed
    if x.decoded == "serve":
        return x if (own.decoded == "serve").all() and (after.decoded != "block").any() else None
    if x.frame / fps - start_s < 0.5:  # a serve the model took for something else
        return None
    # an attack only if both views see one: where they differ it is often a set, a dig or the opponent's hit
    if x.decoded == "attack" and any(getattr(x, c, "attack") != "attack" for c in ("img_action", "traj_action")):
        return None
    # and the team model must say the near team too: where it says the far team the grammar alone made it ours
    if team == "A" and getattr(x, "p_a", 1.0) < 0.5:
        return None
    return x


def rally_signals(rallies: pd.DataFrame, touches: pd.DataFrame, cands: pd.DataFrame, speed: pd.Series,
                  loud_db: np.ndarray, fps: float, team: str = "A", times=None, reject=()) -> pd.DataFrame:
    """One row per point `team` made itself (see point_touch; `touch` is the action of that touch), from ball_rallies.csv,
    ball_touches.csv and candidates.csv (dv). Only rallies `team` won (the next serve or the scoresheet says who).
    `times`: one player's contacts, keeping only the points that player made. `reject`: moments a person refused.
    Signals of a moment:
      spike   ball speed change at the touch
      speed   ball speed in the half second after it (a hard drive, not a soft drop)
      volume  the impact's loudness above the ambient level around it (the crowd alone is not a hit)
      length  touches in the rally
    `peak_s` is the impact, `prev_s` the touch before it (the impact itself if there is none)."""
    dv = touches.merge(cands[["frame", "dv"]], on="frame", how="left").sort_values("frame")
    rows = []
    w = lambda a, b: slice(max(0, int(a / _WIN_S)), int(b / _WIN_S) + 1)
    won = rallies[rallies.winner == team] if "winner" in rallies else rallies.iloc[:0]
    for r in won.itertuples():
        # one frame of slack: start_s / end_s are rounded, and losing the last touch turns a long rally into an ace
        t = dv[(dv.frame >= round(r.start_s * fps) - 1) & (dv.frame <= round(r.end_s * fps) + 1)]
        x = point_touch(t, team, r.start_s, fps)
        if x is None:
            continue
        t_s = x.frame / fps
        if any(abs(t_s - q) < 0.5 for q in reject) or (times is not None and not any(abs(t_s - q) <= 0.8 for q in times)):
            continue
        post = speed[(speed.index >= x.frame) & (speed.index <= x.frame + 0.5 * fps)]
        before = t.frame[t.frame < x.frame]
        rows.append({"rally": r.rally, "start_s": r.start_s, "end_s": r.end_s, "touches": r.touches,
                     "volume": loud_db[w(t_s - 0.1, t_s + 0.2)].max()
                     - max(np.median(loud_db[w(t_s - 4, t_s + 4)]), np.median(loud_db[w(t_s - 0.5, t_s + 0.5)])),  # a sustained sound is no impact
                     "speed": post.max() if len(post) else 0.0, "spike": 0.0 if pd.isna(x.dv) else x.dv,
                     "length": r.touches, "spike_s": t_s, "peak_s": t_s,
                     "prev_s": before.iloc[-1] / fps if len(before) else t_s, "kind": "point", "touch": x.decoded})
    return pd.DataFrame(rows, columns=_COLUMNS)


def rank_rallies(sig: pd.DataFrame) -> pd.DataFrame:
    """Percentile of each signal across the rallies, weighted into `hype` (0-1), best first."""
    if sig.empty:
        return sig.assign(hype=[])
    sig = sig.copy()
    sig["hype"] = sum(w * sig[k].rank(pct=True) for k, w in WEIGHTS.items()) + POINT_BONUS
    return sig.sort_values("hype", ascending=False, ignore_index=True)


def score_parts(parts: list[dict], team: str = "A", audio_sr: int = 16000) -> pd.DataFrame:
    """One ranking over all sets of a match. A part is {set, video, meta, rallies, touches, cands,
    balls}; the result has a `set` column next to `rally`."""
    from .audio import extract_audio

    sig, offset = [], 0
    for p in parts:
        if p["rallies"].empty:  # nothing left after filtering (e.g. no won rallies); still advances the numbering
            offset += int(p.get("rally_total") or 0)
            continue
        fps = p["meta"]["fps"]
        loud = hit_loudness_db(extract_audio(p["video"], 0.0, None, audio_sr), audio_sr)
        sig.append(rally_signals(p["rallies"], p["touches"], p["cands"], ball_speed(p["balls"], fps, p["meta"]["height"]),
                                 loud, fps, team, p.get("player_times"), p.get("reject_times", ())).assign(set=p["set"]))
        sig[-1]["match_rally"] = sig[-1].rally + offset  # numbering runs on across the match's videos
        offset += int(p.get("rally_total") or p["rallies"].rally.max())
    return rank_rallies(pd.concat(sig, ignore_index=True) if sig else pd.DataFrame(columns=[*_COLUMNS, "set", "match_rally"]))


# the last detected touch is often not the last touch: after a serve, play was seen to go on for up to about 7 s
SERVE_AFTER_S = 7.0


def outcome_s(peak_s: float, end_s: float, serve: bool) -> float:
    """Until when footage shows how a point ends: 1 s past the last detected touch and at least 2 s past the hit
    (the landing is no touch), SERVE_AFTER_S past a serve."""
    return max(end_s + 1.0, peak_s + (SERVE_AFTER_S if serve else 2.0))


def clip_window(peak_s: float, end_s: float, prev_s: float, serve: bool = False, max_s: float = 7.0) -> tuple[float, float]:
    """(start, end) of a point's clip: from the previous touch (at least 2.4 s before the hit) until the outcome is
    seen (outcome_s). Over `max_s` only the build-up is trimmed, down to 2.4 s: the end is never cut."""
    lead = peak_s - 2.4
    b = outcome_s(peak_s, end_s, serve)
    return max(0.0, min(prev_s, lead), min(b - max_s, lead)), b


def no_block_chips(state: dict | None, touches: pd.DataFrame) -> dict | None:
    """`state` with the model's "block" chips shown as plain touches (see _POINT_TOUCHES); the CSVs stay as they are.
    shortcut: a hand-labelled block the model saw too is also shown as "touch"."""
    if state is None:
        return None
    seen = set(touches.frame[touches.decoded == "block"])
    return {**state, "touches": [{**t, "label": "touch"} if t["label"] == "block" and t["f"] in seen else t
                                 for t in state["touches"]]}


def cut(video: str, a: float, b: float, out: Path, title: str = "", state: dict | None = None,
        width: int | None = None) -> None:
    """Frame-accurate cut with sound. With a `state` (render.overlay_state) the overlay is drawn on the cut."""
    if state is not None:
        from .render import burn

        with tempfile.TemporaryDirectory() as d:
            raw = Path(d) / "cut.mp4"
            cut(video, a, b, raw)
            burn(raw, out, state, round(float(f"{a:.3f}") * state["fps"]), width, title)
        return
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{a:.3f}", "-t", f"{b - a:.3f}", "-i", str(video),
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-c:a", "aac", "-metadata", f"title={title}",
                    str(out)], check=True)


def make_clips(parts: list[dict], out_dir: Path, title: str, top: int = 10, max_s: float = 7.0,
               team: str = "A") -> pd.DataFrame:
    """The match's best rallies as separate clips (all sets of the match ranked together)."""
    scored = score_parts(parts, team).drop_duplicates(["set", "rally"]).head(top)
    video = {p["set"]: p["video"] for p in parts}
    state = {p["set"]: no_block_chips(p.get("overlay"), p["touches"]) for p in parts}
    out_dir.mkdir(parents=True, exist_ok=True)
    wins = [clip_window(r.peak_s, r.end_s, r.prev_s, r.touch == "serve", max_s) for r in scored.itertuples()]
    scored["clip_start_s"], scored["clip_end_s"] = zip(*wins) if wins else ([], [])
    scored["file"] = [f"clip_{i:02d}_rally{r.match_rally}.mp4" for i, r in enumerate(scored.itertuples(), 1)]
    scored["title"] = [f"{title} - rally {r.match_rally}" for r in scored.itertuples()]
    old = out_dir / ".replaced"  # earlier clips are kept, not deleted
    for f in out_dir.glob("clip_*.mp4"):
        old.mkdir(exist_ok=True)
        f.replace(old / f.name)
    for r in scored.itertuples():
        cut(video[r.set], r.clip_start_s, r.clip_end_s, out_dir / r.file, r.title, state[r.set])
    scored.round(3).to_csv(out_dir / "clips.csv", index=False)
    return scored


# ---------------------------------------------------------------- music reel

MUSIC_SR = 22050
MUSIC_VOLUME = 0.35  # under the match audio (volume 0.9), so hits and the crowd stay audible


def music_dir() -> Path:
    import os

    from .paths import home

    return Path(os.environ.get("THEIA_MUSIC") or home() / "data" / "music")


def is_hype(path: Path, root: Path) -> bool:
    """Labelled hype: the word in the folder path, or in the genre / comment / title / grouping tag."""
    import json

    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format_tags", "-of", "json", str(path)],
                         capture_output=True, text=True).stdout
    tags = json.loads(out or "{}").get("format", {}).get("tags", {})
    text = " ".join([*path.relative_to(root).parts, *(str(v) for v in tags.values())]).lower()
    return "hype" in text


def find_drop(audio: np.ndarray, sr: int = MUSIC_SR) -> dict:
    """{drop_s, beat_s}: the bass drop (biggest jump of low-frequency level after a quieter
    stretch, snapped to the sharpest bass onset) and the beat length from onset autocorrelation."""
    from scipy.signal import butter, sosfilt

    hop = int(sr * 0.02)
    low = sosfilt(butter(4, 150, "low", fs=sr, output="sos"), audio)
    bass = 20 * np.log10(np.sqrt((low[: len(low) // hop * hop].reshape(-1, hop) ** 2).mean(1)) + 1e-5)
    k = lambda sec: int(sec / 0.02)
    cs = np.r_[0, np.cumsum(bass)]
    mean = lambda a, b: (cs[b] - cs[a]) / (b - a)
    n = len(bass)
    ts = np.arange(k(12), n - k(15))
    jump = np.array([mean(t, t + k(2)) - mean(t - k(4), t) for t in ts])
    t0 = int(ts[jump.argmax()])
    lo, hi = t0 - k(0.5), t0 + k(0.5)
    t0 = lo + int(np.diff(bass)[lo:hi].argmax()) + 1
    # beat period: autocorrelation of the full-band onset envelope, 80-170 BPM
    env = np.maximum(np.diff(20 * np.log10(np.abs(audio[: len(audio) // hop * hop].reshape(-1, hop)).mean(1) + 1e-5)), 0)
    ac = np.correlate(env - env.mean(), env - env.mean(), "full")[len(env) - 1:]
    lags = np.arange(int(60 / 170 / 0.02), int(60 / 80 / 0.02) + 1)
    beat = lags[ac[lags].argmax()] * 0.02
    return {"drop_s": t0 * 0.02, "beat_s": float(beat), "dur_s": len(audio) / sr}


def pick_track(seed: str, lib: Path | None = None, song: str = "") -> dict | None:
    """A random hype-labelled song from the library (stable per seed), with its drop and beat."""
    import hashlib
    import json
    import random

    from .audio import extract_audio
    from .paths import home

    lib = lib or music_dir()
    songs = sorted(f for f in lib.rglob("*") if f.suffix.lower() in {".mp3", ".m4a", ".flac", ".wav", ".ogg", ".opus"} and f.is_file()  # not a dead link
                   and is_hype(f, lib) and song.lower() in f.name.lower()) if lib.exists() else []
    cache_f = home() / "work" / "music_analysis.json"
    cache = json.loads(cache_f.read_text()) if cache_f.exists() else {}
    random.Random(seed).shuffle(songs)
    for f in songs:  # first song whose analysis fits a reel
        key = f"{f}:{f.stat().st_mtime_ns}"
        if key not in cache or "dur_s" not in cache[key]:
            cache[key] = find_drop(extract_audio(f, 0.0, None, MUSIC_SR), MUSIC_SR)
            cache_f.write_text(json.dumps(cache))
        if cache[key]["drop_s"] >= 8 and cache[key]["dur_s"] - cache[key]["drop_s"] >= 32:  # room for the second half
            return {"file": str(f), **cache[key]}
    return None


MIN_BEAT_S = 0.65  # songs faster than ~92 BPM are cut in half-time: slow, one beat per hit


MAX_AFTER_BEATS = 8  # a segment never runs longer than this past its hit


def beats_after(peak_s: float, end_s: float, serve: bool, beat_s: float) -> int:
    """Whole beats a segment needs after its hit to show how the point ends (see outcome_s), capped at
    MAX_AFTER_BEATS."""
    end = outcome_s(peak_s, end_s, serve)
    return min(MAX_AFTER_BEATS, int(np.ceil((end - peak_s) / beat_s - 1e-6)))


def plan_reel(scored: pd.DataFrame, beat_s: float, drop_s: float, target_s: float = 45.0,
              dur_s: float = np.inf) -> tuple[list[tuple[str, float, float]], float]:
    """(segments, lead_s). A segment is (set, source start_s, length_s) in whole beats: 1 to 3 before the hit (shorter
    as the reel builds), then as many as the point needs to end (see beats_after). Intensity builds: weaker moments
    first, the best one hits exactly on the bass drop (lead_s into the song), then the strong ones, ending on the
    second best. The whole stays within `target_s` and the song (`dur_s`)."""
    while beat_s < MIN_BEAT_S:
        beat_s *= 2
    moments = sorted(((r.hype, r.set, r.peak_s, beats_after(r.peak_s, r.end_s, r.touch == "serve", beat_s))
                      for r in scored.itertuples()), reverse=True)
    best_h, bset, best, best_after = moments[0]
    best_after = max(4, best_after)
    # moments of one rally are seconds apart: keep one only if its footage overlaps no better one's
    spans = [(bset, best - 4 * beat_s, best + best_after * beat_s)]
    rest = []
    for m in moments[1:]:
        lo, hi = m[2] - 3 * beat_s, m[2] + m[3] * beat_s
        if all(m[1] != st or hi <= a + 1e-6 or lo >= b - 1e-6 for st, a, b in spans):
            spans.append((m[1], lo, hi))
            rest.append(m)
    build = 4 * beat_s  # the best moment's run-up, ending on the drop
    for n in range(len(rest), -1, -1):  # as many of the strongest as fit
        chosen = sorted(rest[:n], key=lambda m: m[0])  # weakest first
        t_pre, nbs = 0.0, []
        for i, m in enumerate(chosen):  # the cuts speed up: 3 beats before the hit, then 2; after the drop 2, then 1
            nb = 3 if i < 2 else 2
            d = (nb + m[3]) * beat_s
            if t_pre >= 0.4 * target_s or t_pre + d + build > drop_s:  # the song must have room for the build-up
                break
            nbs.append(nb)
            t_pre += d
        post = chosen[len(nbs):]
        post_nb = [2 if i < max(1, len(post) // 4) else 1 for i in range(len(post))]
        tail = best_after * beat_s + sum((nb + m[3]) * beat_s for m, nb in zip(post, post_nb))
        if t_pre + build + tail <= target_s + 1e-6 and tail <= dur_s - drop_s:
            break
    at = lambda m, nb: (m[1], m[2] - nb * beat_s, (nb + m[3]) * beat_s)
    plan = [at(m, nb) for m, nb in zip(chosen, nbs)]
    plan += [(bset, best - build, build), (bset, best, best_after * beat_s)]
    plan += [at(m, nb) for m, nb in zip(post, post_nb)]
    return plan, t_pre + build


def make_reel(parts: list[dict], out: Path, seed: str, title: str, target_s: float = 45.0,
              team: str = "A", song: str = "") -> dict | None:
    """30-60 s compilation of a match's hottest moments (across all its sets), cut on the beat of
    a hype song so the best moment hits the bass drop. None without a hype-labelled song."""
    track = pick_track(seed, song=song)
    if track is None:
        return None
    scored = score_parts(parts, team)
    if scored.empty:
        return None
    video = {p["set"]: p["video"] for p in parts}
    plan, lead = plan_reel(scored, track["beat_s"], track["drop_s"], min(max(target_s, 30.0), 60.0), track["dur_s"])
    total = sum(d for _, _, d in plan)
    cuts = "".join(f"[{i}:v]setpts=PTS-STARTPTS,fps=30,scale=1280:720:force_original_aspect_ratio=decrease,"
                   f"pad=1280:720:-1:-1,setsar=1[v{i}];" for i in range(len(plan)))
    state = {p["set"]: no_block_chips(p.get("overlay"), p["touches"]) for p in parts}
    tmp = tempfile.TemporaryDirectory()  # overlaid segments; removed when the reel is written
    cmd = ["ffmpeg", "-y", "-v", "error"]
    for i, (st, a, d) in enumerate(plan):
        a = max(0.0, a)
        if state[st] is None:
            cmd += ["-ss", f"{a:.3f}", "-t", f"{d:.3f}", "-i", str(video[st])]
        else:
            seg = Path(tmp.name) / f"seg{i:02d}.mp4"
            cut(video[st], a, a + d, seg, state=state[st], width=1280)
            cmd += ["-t", f"{d:.3f}", "-i", str(seg)]
    cmd += ["-ss", f"{track['drop_s'] - lead:.3f}", "-t", f"{total:.3f}", "-i", track["file"]]
    # the match's own sound stays in the mix (under the song) so hits and crowd are still heard
    n = len(plan)
    ga = "".join(f"[{i}:a]asetpts=PTS-STARTPTS,afade=t=in:d=0.03,afade=t=out:st={d - 0.03:.3f}:d=0.03[a{i}];"
                 for i, (_, _, d) in enumerate(plan))
    cmd += ["-filter_complex", cuts + "".join(f"[v{i}]" for i in range(n)) + f"concat=n={n}:v=1:a=0[v];" + ga
            + "".join(f"[a{i}]" for i in range(n)) + f"concat=n={n}:v=0:a=1,volume=0.9[g];"
            f"[{n}:a]volume={MUSIC_VOLUME},afade=t=in:d=0.3,afade=t=out:st={total - 1.5:.2f}:d=1.5[m];"
            "[g][m]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.95[a]",
            "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-metadata", f"title={title} hype reel", "-movflags", "+faststart", str(out)]
    with tmp:
        subprocess.run(cmd, check=True)
    return {**track, "length_s": round(total, 1), "segments": len(plan), "sets": sorted({st for st, _, _ in plan})}
