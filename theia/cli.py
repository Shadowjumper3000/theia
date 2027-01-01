"""theia: volleyball video -> player/ball tracking, bird's-eye map, box score.

Work is organised per game, split into sets (any independently processable piece:
a set, a half, one camera position). You edit input/<game>/, results land in
output/<game>/, machine data in work/, models in models/.

  theia game new 2026-09-27_club --video ~/Downloads/GX013416.MP4 --team-a Us --team-b Them
  theia calibrate 2026-09-27_club --name court1 --frame 5:00     # once per camera position
  theia set add 2026-09-27_club set1 --court court1 --end 8:27
  theia set add 2026-09-27_club set2 --court court2 --start 8:55
  theia run 2026-09-27_club --device intel:cpu                   # all sets (--jobs N in parallel)
  theia roster 2026-09-27_club set1                              # name player slots by hand
  theia analyze 2026-09-27_club set1                             # re-run the cheap stages
  theia merge 2026-09-27_club                                    # one stat sheet for the match

Times accept frames (1500), m:ss (8:27) or h:mm:ss.
"""
from __future__ import annotations

import argparse
import contextlib
from dataclasses import replace
import json
import sys

import numpy as np
from pathlib import Path

import cv2

from .court import Court, calibrate_interactive
from .paths import Game
from .settings import Settings


# ---------------------------------------------------------------- helpers

def _fps(video: str) -> float:
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    return fps


def _to_frame(value: str | None, video: str) -> int | None:
    """'1500' -> frame 1500, '8:27' / '1:08:27' -> frame at that time."""
    if value is None:
        return None
    if ":" not in value:
        return int(value)
    secs = 0.0
    for part in value.split(":"):
        secs = secs * 60 + float(part)
    return int(round(secs * _fps(video)))


def _frame(video: str, idx: int):
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"cannot read frame {idx} of {video}")
    return frame


def _settings(game: Game, override: str | None) -> Settings:
    """Defaults <- game.json "settings" <- --settings file."""
    cfg = dict(game.load().get("settings", {}))
    if override:
        cfg.update(json.loads(Path(override).read_text()))
    return Settings(**cfg)


def _set_context(args, set_id: str, need_court: bool = True):
    game = Game.open(args.game)
    try:
        cfg = game.set_config(set_id)
    except KeyError as e:
        raise SystemExit(str(e))
    sp = game.set(set_id)
    if cfg.get("court") is None:
        if need_court:
            raise SystemExit(f"set {set_id} has no calibration yet: `theia calibrate {game.id} --set {set_id} --name <court>`"
                             f" then `theia set add {game.id} {set_id} --court <court> ...`")
        court = None
    else:
        from .who import court_name

        court = Court.load(game.calib(court_name(cfg["court"])))  # these stages take one position per set
    return game, sp, cfg, court, _settings(game, args.settings)


def _sets(args) -> list[str]:
    game = Game.open(args.game)
    wanted = getattr(args, "sets", None) or game.sets()
    if not wanted:
        raise SystemExit(f"{game.id} has no sets yet; add one with `theia set add`")
    return wanted


# ---------------------------------------------------------------- game / calibration / sets

def cmd_game_new(args):
    g = Game.create(args.game, args.video, args.team_a, args.team_b)
    print(f"created {g.root}")


def cmd_game_show(args):
    g = Game.open(args.game)
    cfg = g.load()
    print(f"{g.id}: {cfg['video']}\nteams: A = {cfg['teams']['A']}, B = {cfg['teams']['B']}")
    for sid, sc in cfg.get("sets", {}).items():
        sp = g.set(sid)
        stages = (("detect", sp.work / "meta.json"), ("pose", sp.work / "pose.csv"),
                  ("analyze", sp.out("stats.csv")), ("render", sp.out("birdseye.mp4")))
        done = [name for name, f in stages if f.exists()]
        print(f"  {sid}: court {sc['court']}, frames {sc['start']}-{sc['end'] or 'end'}  done: {', '.join(done) or '-'}")


def cmd_calibrate(args):
    g = Game.open(args.game)
    video = g.video_for(args.set) if args.set else g.video
    frame = _frame(video, _to_frame(args.frame, video))
    court = calibrate_interactive(frame)
    path = g.calib(args.name)
    court.save(path)
    cv2.imwrite(str(path.with_suffix(".png")), court.draw_overlay(frame))
    print(f"saved {path} (mean error {court.reprojection_error():.2f} m); check the overlay in {path.with_suffix('.png')}")


def cmd_set_add(args):
    g = Game.open(args.game)
    video = args.video or g.video
    sp = g.add_set(args.set, args.court, _to_frame(args.start, video) or 0, _to_frame(args.end, video), args.video)
    print(f"added set {sp.id} to {g.config}")


# ---------------------------------------------------------------- stages (per set)

def stage_detect(args, set_id: str):
    from .detect import detect_video

    game, sp, cfg, court, s = _set_context(args, set_id)
    detect_video(game.video_for(set_id), sp.work, s, start=cfg["start"], end=cfg["end"], ocr=not args.no_ocr,
                 ball_weights=args.ball_weights, device=args.device, court=court)


def stage_ball(args, set_id: str):
    from .vballnet import detect_ball

    game, sp, cfg, court, s = _set_context(args, set_id)
    meta = json.loads((sp.work / "meta.json").read_text())
    detect_ball(game.video_for(set_id), sp.work / "balls_vballnet.csv", meta["start"], meta["end"], sample_fps=s.ball_fps,
                grid_model=s.ball_grid_model)


def stage_numbers(args, set_id: str):
    import pandas as pd

    from .numbers import read_numbers

    game, sp, cfg, court, s = _set_context(args, set_id)
    if not (sp.work / "player_tracks.csv").exists():
        stage_analyze(args, set_id, quiet=True)
    rosters = game.load().get("rosters")  # optional {"A": [1, 4, 7, ...], "B": [...]}: valid shirt numbers
    out = read_numbers(game.video_for(set_id), pd.read_csv(sp.work / "player_tracks.csv"),
                       pd.read_csv(sp.work / "detections.csv"), rosters, s.ocr_backend)
    out.to_csv(sp.work / "numbers.csv", index=False)
    print(f"[{set_id}] slot numbers:\n{out.drop(columns='reads').to_string(index=False)}")


def stage_analyze(args, set_id: str, quiet: bool = False):
    from .analyze import analyze, save, summary

    game, sp, cfg, court, s = _set_context(args, set_id)
    a = analyze(sp, court, s)
    save(a, sp)
    if not quiet:
        print(f"[{set_id}]\n{summary(a)}")
        print(a.stats.to_string(index=False))
    return a


def stage_pose(args, set_id: str):
    import pandas as pd

    from .pose import contact_frames, run_pose

    game, sp, cfg, court, s = _set_context(args, set_id)
    contacts_csv = sp.work / "contacts.csv"
    if not contacts_csv.exists():
        stage_analyze(args, set_id, quiet=True)
    fps = json.loads((sp.work / "meta.json").read_text())["fps"]
    frames = contact_frames(pd.read_csv(contacts_csv), fps, s)
    run_pose(game.video_for(set_id), sp.work, frames, pd.read_csv(sp.work / "detections.csv"), s, args.device)


def stage_render(args, set_id: str, a=None):
    from .render import render

    game, sp, *_ = _set_context(args, set_id)
    if a is None:
        a = stage_analyze(args, set_id, quiet=True)
    path = render(game.video_for(set_id), a, sp.out("birdseye.mp4"), side_by_side=not args.map_only)
    print(f"[{set_id}] wrote {path}")


def run_set(args, set_id: str):
    """detect -> analyze -> pose -> analyze -> render, for one set."""
    stage_detect(args, set_id)
    stage_ball(args, set_id)
    stage_analyze(args, set_id, quiet=True)  # first pass: finds the contacts pose should look at
    if not args.no_pose:
        stage_pose(args, set_id)
    a = stage_analyze(args, set_id)
    stage_render(args, set_id, a)


def _run_logged(args, set_id: str) -> str:
    """Worker entry point: one set, output into the set's run.log (parallel runs would interleave)."""
    sp = Game.open(args.game).set(set_id)
    with open(sp.log, "w", buffering=1) as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        run_set(args, set_id)
    return set_id


def cmd_run(args):
    sets = _sets(args)
    if args.jobs <= 1 or len(sets) == 1:
        for sid in sets:
            run_set(args, sid)
        return
    from concurrent.futures import ProcessPoolExecutor, as_completed

    print(f"running {len(sets)} sets on {args.jobs} workers; progress in each set's run.log")
    with ProcessPoolExecutor(args.jobs) as pool:
        futs = {pool.submit(_run_logged, args, sid): sid for sid in sets}
        for fut in as_completed(futs):
            try:
                print(f"[{fut.result()}] done")
            except Exception as e:
                print(f"[{futs[fut]}] FAILED: {e}", file=sys.stderr)


def per_set(stage):
    def cmd(args):
        for sid in _sets(args):
            stage(args, sid)
    return cmd


def stage_candidates(args, set_id: str):
    """Touch candidates from the ball alone (VballNet pass + direction changes): what the
    labelling tool steps through. Needs no calibration and no player detection."""
    import pandas as pd

    from .ball import build_ball_track
    from .events import detect_contacts
    from .vballnet import detect_ball, warn_weak_balls

    game, sp, cfg, court, s = _set_context(args, set_id, need_court=False)
    video = game.video_for(set_id)
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    start, end = cfg["start"], cfg["end"] or total
    balls_csv = sp.work / "balls_vballnet.csv"
    if not balls_csv.exists():
        detect_ball(video, balls_csv, start, end, threads=args.threads, sample_fps=s.ball_fps,
                    grid_model=s.ball_grid_model)
    warn_weak_balls(balls_csv, s.ball_grid_model)
    ball = build_ball_track(pd.read_csv(balls_csv), start, end, H, fps, s)
    # a lower bar than analyze's contacts: the action classifier weeds out non-touches well,
    # a touch without a candidate is lost for good
    contacts = detect_contacts(ball, start, fps, H, pd.DataFrame(), court, replace(s, contact_dv=s.candidate_dv))
    out = pd.DataFrame([vars(c) for c in contacts])
    # keep only candidates inside likely rallies (whistle + fast ball flight): warm-up, timeouts
    # and balls knocked back to the server are not worth labelling
    from .audio import whistles_for_video
    from .events import whistle_windows

    try:
        wh = whistles_for_video(video, start / fps, end / fps, s, cache=sp.work / "whistles.csv")
        wins = whistle_windows(ball, start, fps, H, [int(round(a * fps)) for a, _ in wh], s)
    except Exception as e:
        print(f"[{set_id}] whistle filter skipped: {e}")
        wins = []
    if wins and len(out):
        inside = np.zeros(len(out), dtype=bool)
        group = np.full(len(out), -1)
        for k, (a, b) in enumerate(wins):
            m = out.frame.between(a, b).to_numpy()
            inside |= m
            group[m] = k
        out = out.assign(window=group)  # the labelling tool can skip a whole dead stretch at once
        # ... and near real play: a fast (serve / attack speed) flight within a second
        speed = np.nan_to_num(np.hypot(*np.diff(ball, axis=0).T) / H)
        fast = np.convolve(speed >= s.ball_fast_frac, np.ones(int(2 * fps) + 1), mode="same") > 0
        inside &= fast[np.clip(out.frame.to_numpy() - start, 0, len(fast) - 1)]
        out = out.assign(in_rally=inside)
        print(f"[{set_id}] {int(inside.sum())} of {len(out)} candidates fall inside {len(wins)} likely rallies")
        out = out[inside]
    prev = sp.work / "candidates.csv"
    if prev.exists() and len(out):  # keep every earlier candidate: labels refer to their frames
        old = pd.read_csv(prev)
        sep = int(round(s.contact_min_sep_s * fps))
        near = np.abs(out.frame.to_numpy()[:, None] - old.frame.to_numpy()[None]).min(1) < sep
        out = pd.concat([old, out[~near]], ignore_index=True).sort_values("frame")
        print(f"[{set_id}] kept {len(old)} earlier candidates, added {int((~near).sum())}")
    out.to_csv(prev, index=False)
    meta = sp.work / "meta.json"
    if not meta.exists():
        meta.write_text(json.dumps({"video": video, "fps": fps, "width": W, "height": H, "start": start, "end": end}))
    print(f"[{set_id}] {len(out)} touch candidates -> {sp.work / 'candidates.csv'}")


def stage_fix_teams(args, set_id: str):
    from .label import fix_teams

    game, sp, *_ = _set_context(args, set_id, need_court=False)
    fps = json.loads((sp.work / "meta.json").read_text())["fps"]
    fix_teams(game.video_for(set_id), game.root / f"{set_id}_touch_labels.csv", fps)


def cmd_actions(args):
    """Learned touch actions for whole sets from the ball alone: one model trained on every
    labelled set of the game (hand labels weigh more than contact-sheet labels), then the
    rally grammar, then rallies and a score from the serve sequence. Team-level stats only."""
    from .actions import evaluate, run_set, set_inputs, train_game
    import pandas as pd

    from .stats import player_stats, rally_log, touch_log

    from . import courtside, fixes
    from .vballnet import warn_weak_balls

    game = Game.open(args.game)
    s = _settings(game, args.settings)
    inputs = {}
    wanted = _sets(args)
    for sid in game.sets():  # only sets to predict or with labels: features of the rest cost minutes and memory
        w = game.set(sid).work
        labelled = (game.root / f"{sid}_touch_labels.csv").exists() or any((w / "labelsheets").glob("ai_labels*.csv"))
        if (w / "candidates.csv").exists() and (sid in wanted or labelled):
            inputs[sid] = set_inputs(game, sid)
    donors = {}
    for gid in args.train_on or []:  # labelled sets of other games train the model too
        dg = Game.open(gid)
        for sid in dg.sets():
            if (dg.set(sid).work / "candidates.csv").exists():
                donors[f"{gid}/{sid}"] = set_inputs(dg, sid)
    shared = None if args.holdout else train_game({**donors, **inputs}, args.use_all)
    if shared and not args.use_all:  # honest numbers: hand labels in minutes the model never trained on
        ev = evaluate(shared, {**donors, **inputs})
        (game.output / "model_eval.json").write_text(json.dumps(ev, indent=1))
        print("held-out hand labels:", json.dumps(ev))
    for sid in wanted:
        if sid not in inputs:
            print(f"[{sid}] no candidates yet: `theia candidates {game.id} {sid}`")
            continue
        warn_weak_balls(game.set(sid).work / "balls_vballnet.csv", s.ball_grid_model)
        model = shared or train_game({**donors, **{k: v for k, v in inputs.items() if k != sid}})
        fps = inputs[sid]["meta"]["fps"]
        court = courtside.for_set(game, sid, fps)
        if court is not None:
            print(f"[{sid}] calibrated: team by side of the net (reads the video once, then cached)")
        touches, rallies = run_set(model, inputs[sid], s, court)
        if court is not None:
            court.close()
        sp = game.set(sid)
        cands = pd.read_csv(sp.work / "candidates.csv").drop_duplicates("frame")[["frame", "image_xy"]]
        pred, _ = model.predict(inputs[sid]["frames"], inputs[sid]["img"], inputs[sid]["traj"], adjust=s.action_prior_strength)
        pred[["frame", "action", "action_p", "p_a", "p_touch", "p_serve", "img_action", "traj_action", "disagree", "uncertainty"]].to_csv(sp.work / "uncertainty.csv", index=False)
        touches = touches.merge(cands, on="frame", how="left").assign(time_s=(touches.frame / fps).round(2))
        touches.to_csv(sp.out("ball_touches.csv"), index=False)
        log = rally_log(rallies, fps)
        log.to_csv(sp.out("ball_rallies.csv"), index=False)
        if game.id == "web" and "start_s" in log:
            fixes.apply(sid, log)  # says which hand fixes no longer find their rally
        player_stats(rallies).to_csv(sp.out("ball_stats.csv"), index=False)
        touch_log(rallies, fps).to_csv(sp.out("ball_touch_log.csv"), index=False)
        last = log.iloc[-1] if len(log) else {"score_A": 0, "score_B": 0}
        print(f"[{sid}] {len(touches)} touches, {len(rallies)} rallies, score A {last['score_A']} - {last['score_B']} B"
              f" -> {sp.out('ball_rallies.csv')}")
        if args.render:
            render_set(game, sid)


def render_set(game, sid: str, rallies: list[int] | None = None) -> None:
    from .render import overlay_state, render_rallies

    out = game.set(sid).out("ball_actions.mp4")
    if render_rallies(game.video_for(sid), overlay_state(game, sid, tags=True), out, rallies):
        print(f"[{sid}] video -> {out}")
    else:
        print(f"[{sid}] no rallies to render: run `theia actions {game.id} {sid}` first, or check --rallies")


def cmd_overlay(args):
    """Rallies of a set (or of every set of a match) with the overlay and the video's sound, from the saved CSVs."""
    game = Game.open(args.game)
    sets = [args.target] if args.target in game.sets() else match_groups(game, [args.target]).get(args.target)
    if not sets:
        raise SystemExit(f"{args.target!r} is neither a set nor a match of {game.id}")
    for sid in sets:
        render_set(game, sid, args.rallies)


def match_groups(game, ids: list[str]) -> dict[str, list[str]]:
    """match id -> its sets. A set belongs to the match named in its config (`match`), else to
    its own. `ids` may name sets or matches."""
    groups: dict[str, list[str]] = {}
    for sid in game.sets():
        groups.setdefault(game.set_config(sid).get("match") or sid, []).append(sid)
    if ids:
        keep = {m for m, ss in groups.items() if m in ids or set(ss) & set(ids)}
        groups = {m: ss for m, ss in groups.items() if m in keep}
    return groups


def _match_parts(game, mid: str, sets: list[str], team: str = "A", player: tuple[int, int] | None = None,
                 overlay: bool = True) -> tuple[list[dict], str]:
    """Analysed sets of a match as inputs for clips.make_*, and the match title. Rallies carry the manual fixes;
    ignored ones are dropped. With a scoresheet only rallies the sheet says `team` won are kept (an opponent's point
    is never a highlight; unmatched rallies are dropped as unverifiable). `player` = (shirt number, match's player id
    lookup done by caller): only rallies that shirt number touched (of those, clips.py keeps the player's own points)."""
    import pandas as pd

    from . import fixes
    from .render import overlay_state
    from .sheet import get as get_sheet, sheet_winners
    from .who import player_touches, trusted_reads

    has_sheet = bool((get_sheet(mid) or {}).get("data"))
    parts = []
    for k, sid in enumerate(sets):
        sp = game.set(sid)
        r, t = sp.out("ball_rallies.csv"), sp.out("ball_touches.csv")
        if not (r.exists() and t.exists()):
            continue
        R = fixes.apply(sid, pd.read_csv(r))
        total = int(R.rally.max())
        live = R[~R.ignore].reset_index(drop=True)
        if has_sheet:
            win = sheet_winners(mid, k, live.to_dict("records"))
            if any(w is not None for w in win):  # the sheet covers this video
                live = live[[w == team for w in win]].assign(winner=team)  # the sheet decides who won
        if player:
            mine = player_touches(trusted_reads(t.parent, sid), player[0]).time_s.to_numpy()
            live = live[[bool(((mine >= x.start_s - 0.3) & (mine <= x.end_s + 0.3)).any()) for x in live.itertuples()]]
        parts.append({"set": sid, "overlay": overlay_state(game, sid, tags=True) if overlay else None,
                      "reject_times": [x["time_s"] for x in fixes.rejected(mid) if x["set"] == sid],
                      "video": game.video_for(sid), "meta": json.loads((sp.work / "meta.json").read_text()),
                      "rallies": live, "rally_total": total, "touches": pd.read_csv(t), "player_times": mine if player else None,
                      "cands": pd.read_csv(sp.work / "candidates.csv"), "balls": pd.read_csv(sp.work / "balls_vballnet.csv")})
    m = game.load().get("matches", {}).get(mid, {})
    return parts, m.get("title", mid) + (f" ({m['date']})" if m.get("date") else "")


def cmd_clips(args):
    """Clips of the team's best points (all sets of a match ranked together); needs `actions` first."""
    from .clips import make_clips

    game = Game.open(args.game)
    for mid, sets in match_groups(game, args.sets).items():
        parts, title = _match_parts(game, mid, sets, args.team, overlay=not args.no_overlay)
        if not parts:
            print(f"[{mid}] none of {sets} analysed: run `theia actions {game.id}` first")
            continue
        scored = make_clips(parts, game.output / f"{mid}_clips", title, args.top, args.max_s, args.team)
        print(f"[{mid}] {len(scored)} clips from {len(parts)} of {len(sets)} sets -> {game.output / f'{mid}_clips'}")


def cmd_who(args):
    """Who touched and their shirt number, voted over the player's track (pretrained YOLO11 + PARSeq); needs `actions`."""
    import pandas as pd

    from . import fixes
    from .players import roster_of
    from .who import courts_of, read_touches

    game = Game.open(args.game)
    for sid in args.sets or game.sets():
        src, out = game.output / f"{sid}_ball_touches.csv", game.output / f"{sid}_ball_players.csv"
        rp = game.output / f"{sid}_ball_rallies.csv"
        done = out.exists() and "state" in pd.read_csv(out, nrows=0)  # older files hold single reads: redo them
        if not (src.exists() and rp.exists()) or done:
            print(f"[{sid}] {'done already' if done else 'not analysed'}")
            continue
        meta = game.set(sid).work
        fps = json.loads((meta / "meta.json").read_text())["fps"]
        court = courts_of(game, sid, fps)
        if court is None:
            print(f"[{sid}] no court calibration: spectators are read too")
        d, boxes, reads = read_touches(str(game.video_for(sid)), pd.read_csv(src), fixes.apply(sid, pd.read_csv(rp)), fps,
                                       roster_of(game.set_config(sid).get("match") or sid), court=court)
        boxes.to_csv(game.output / f"{sid}_ball_boxes.csv", index=False)
        reads.to_csv(meta / "number_reads.csv", index=False)
        d.to_csv(out, index=False)
        print(f"[{sid}] {len(d)} near-team touches, number confirmed for {(d.state == 'confirmed').sum()} -> {out}")


def cmd_reel(args):
    """30-60 s hype reel per match (or of one player across matches), set to a hype-labelled song, best moment on the bass drop."""
    from .clips import make_reel

    game = Game.open(args.game)
    if args.player:
        from . import db

        with db.conn() as c:
            pl = c.execute("select name from players where id=?", (args.player,)).fetchone()
            ent = c.execute("select match,number from roster where player_id=? and team='A'", (args.player,)).fetchall()
        if not pl or not ent:
            raise SystemExit("player unknown or not on any scoresheet roster")
        parts = []
        for e in ent:
            sets = match_groups(game, [e["match"]]).get(e["match"], [])
            parts += _match_parts(game, e["match"], sets, "A", (e["number"], args.player), not args.no_overlay)[0]
        out = game.output / f"player_{args.player}_reel.mp4"
        info = make_reel(parts, out, args.seed or str(args.player), pl["name"], args.length, "A", args.song) if parts else None
        if info is None:
            raise SystemExit(f"no reel for {pl['name']}: no point of their own in a rally their team won where the shirt number is read (needs `theia who`, a scoresheet roster and a hype song)")
        print(f"[{pl['name']}] {info['length_s']}s reel -> {out}")
        return
    for mid, sets in match_groups(game, args.sets).items():
        parts, title = _match_parts(game, mid, sets, args.team, overlay=not args.no_overlay)
        out = game.output / f"{mid}_reel.mp4"
        info = make_reel(parts, out, args.seed or mid, title, args.length, args.team, args.song) if parts else None
        if info is None:
            raise SystemExit(f"[{mid}] no reel: need analysed sets (`theia actions`) and a song labelled hype in the music folder (THEIA_MUSIC)")
        print(f"[{mid}] {info['length_s']}s reel from {info['sets']} to {Path(info['file']).name} (drop {info['drop_s']:.1f}s) -> {out}")


def stage_label(args, set_id: str):
    import pandas as pd

    from .label import label_touches

    game, sp, *_ = _set_context(args, set_id, need_court=False)
    contacts = sp.work / "contacts.csv"
    candidates = sp.work / "candidates.csv"
    source = candidates if candidates.exists() else contacts  # candidates carry the rally grouping (skip key)
    if not source.exists():
        raise SystemExit(f"nothing to label yet for {set_id}: run `theia candidates {game.id} {set_id}` first")
    tracks = sp.work / "player_tracks.csv"
    fps = json.loads((sp.work / "meta.json").read_text())["fps"]
    label_touches(game.video_for(set_id), pd.read_csv(source),
                  pd.read_csv(tracks) if tracks.exists() else pd.DataFrame(),
                  game.root / f"{set_id}_touch_labels.csv", fps)


def cmd_roster(args):
    from .roster import make_roster

    game = Game.open(args.game)
    for sid in _sets(args):
        a = stage_analyze(args, sid, quiet=True)
        sp = game.set(sid)
        sheet, js = make_roster(game.video_for(sid), a, sp.out("roster.png"), sp.roster)
        print(f"[{sid}] open {sheet}, write each slot's jersey number (or a name) into {js}, then `theia analyze`")


def cmd_merge(args):
    import pandas as pd

    from .stats import merge_stats

    game = Game.open(args.game)
    cfg = game.load()
    sets = [sid for sid in game.sets() if game.set(sid).out("stats.csv").exists()]
    if not sets:
        raise SystemExit("no analysed sets to merge")
    stats = merge_stats([pd.read_csv(game.set(sid).out("stats.csv")) for sid in sets])
    stats["team_name"] = stats.team.map(cfg["teams"])
    rallies = pd.concat([pd.read_csv(game.set(sid).out("rallies.csv")).assign(set=sid) for sid in sets],
                        ignore_index=True)
    out = game.output
    stats.to_csv(out / "match_stats.csv", index=False)
    rallies.to_csv(out / "match_rallies.csv", index=False)
    with pd.ExcelWriter(out / "match_stats.xlsx") as xl:
        stats.to_excel(xl, sheet_name="players", index=False)
        rallies.to_excel(xl, sheet_name="rallies", index=False)
    print(f"merged {', '.join(sets)} -> {out}")
    print(stats.to_string(index=False))


# ---------------------------------------------------------------- argument parsing

def main(argv=None):
    p = argparse.ArgumentParser(prog="theia", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("game", help="create / inspect a game").add_subparsers(dest="game_cmd", required=True)
    gn = g.add_parser("new", help="register a game and its video")
    gn.add_argument("game")
    gn.add_argument("--video", required=True)
    gn.add_argument("--team-a", default="A", help="name of the team calibrated as side A")
    gn.add_argument("--team-b", default="B")
    gn.set_defaults(fn=cmd_game_new)
    gs = g.add_parser("show", help="sets and which stages are done")
    gs.add_argument("game")
    gs.set_defaults(fn=cmd_game_show)

    c = sub.add_parser("calibrate", help="click court keypoints for one camera position")
    c.add_argument("game")
    c.add_argument("--name", default="court1", help="calibration name, e.g. court1")
    c.add_argument("--frame", default="0", help="frame or time (8:30) to calibrate on")
    c.add_argument("--set", help="calibrate on this set's video (when sets have their own files)")
    c.set_defaults(fn=cmd_calibrate)

    st = sub.add_parser("set", help="define sets").add_subparsers(dest="set_cmd", required=True)
    sa = st.add_parser("add", help="add a set: a time range filmed from one calibrated camera position")
    sa.add_argument("game")
    sa.add_argument("set")
    sa.add_argument("--court", help="calibration name (can be added later; labelling works without)")
    sa.add_argument("--video", help="this set's own video file (default: the game's video)")
    sa.add_argument("--start", default="0")
    sa.add_argument("--end")
    sa.set_defaults(fn=cmd_set_add)

    def stage_parser(name, help, fn, sets_opt=True):
        sp = sub.add_parser(name, help=help)
        sp.add_argument("game")
        if sets_opt:
            sp.add_argument("sets", nargs="*", help="sets to process (default: all)")
        sp.add_argument("--settings", help="JSON file overriding Settings fields")
        sp.set_defaults(fn=fn)
        return sp

    def detect_opts(sp):
        sp.add_argument("--no-ocr", action="store_true", help="skip jersey number OCR (faster)")
        sp.add_argument("--ball-weights", help="YOLO weights fine-tuned on volleyballs")
        sp.add_argument("--device", default="cpu", help="cpu, intel:cpu / intel:gpu (OpenVINO), cuda:0, mps")

    run = stage_parser("run", "all stages for the given sets", cmd_run)
    detect_opts(run)
    run.add_argument("--no-pose", action="store_true")
    run.add_argument("--map-only", action="store_true", help="bird's-eye map without the source video")
    run.add_argument("--jobs", type=int, default=1, help="process this many sets in parallel")

    d = stage_parser("detect", "stage 1: detection, tracking, appearance, OCR (slow)", per_set(stage_detect))
    detect_opts(d)
    stage_parser("ball", "stage 1b: VballNet ball detection (adds to YOLO's ball candidates)", per_set(stage_ball))
    stage_parser("analyze", "stage 2: identity, rallies, stats (seconds)", per_set(stage_analyze))
    stage_parser("numbers", "read jersey numbers per player slot from its best views", per_set(stage_numbers))
    po = stage_parser("pose", "stage 3: body keypoints around contacts", per_set(stage_pose))
    po.add_argument("--device", default="cpu")
    r = stage_parser("render", "stage 4: bird's-eye video", per_set(stage_render))
    r.add_argument("--map-only", action="store_true")
    stage_parser("roster", "contact sheet + roster.json to name player slots by hand", cmd_roster)
    ft = stage_parser("fix-teams", "re-set the team of already labelled touches (N near / F far)", None)
    ft.set_defaults(fn=per_set(stage_fix_teams))
    ca = stage_parser("candidates", "ball-only pass: touch candidates to label (no calibration needed)",
                      per_set(stage_candidates))
    ca.add_argument("--threads", type=int, default=6, help="CPU threads for the ball network")
    ac = stage_parser("actions", "learned touch actions, rallies and score from the ball alone (no calibration)",
                      cmd_actions)
    ac.add_argument("--render", action="store_true", help="also cut a video of the rallies with touches and score")
    ac.add_argument("--train-on", nargs="+", metavar="GAME", help="also train on the labelled sets of these games")
    ac.add_argument("--use-all", action="store_true", help="train on validation and test minutes too (no held-out numbers)")
    ac.add_argument("--holdout", action="store_true", help="predict each set with a model that never saw its labels")
    cl = stage_parser("clips", "short clips of the best points; needs `actions`",
                      cmd_clips)
    cl.add_argument("--top", type=int, default=10, help="number of clips")
    cl.add_argument("--team", default="A", choices="AB", help="whose highlights (A = near the camera)")
    cl.add_argument("--max-s", type=float, default=7.0, help="seconds a clip is trimmed towards by shortening its build-up; its end is never cut")
    ov = stage_parser("overlay", "rallies with ball, touches, score and sound, from the saved CSVs", cmd_overlay,
                      sets_opt=False)
    ov.add_argument("target", help="a set or a match id")
    ov.add_argument("--rallies", type=int, nargs="+", help="only these rally numbers (default: all)")
    stage_parser("who", "who made each near-team touch and their shirt number; needs `actions`", cmd_who)
    rl = stage_parser("reel", "30-60 s hype reel cut to a hype song, best moment on the bass drop; needs `actions`",
                      cmd_reel)
    rl.add_argument("--song", default="", help="part of a hype song's file name")
    rl.add_argument("--player", type=int, help="reel of this player id (database) across their matches")
    rl.add_argument("--seed", help="pick another song / take (default: the match id)")
    rl.add_argument("--team", default="A", choices="AB", help="whose highlights (A = near the camera)")
    rl.add_argument("--length", type=float, default=45.0, help="target seconds, 30-60")
    for p_ in (cl, rl):
        p_.add_argument("--no-overlay", action="store_true", help="plain cuts, nothing drawn on the video")
    stage_parser("label", "label touches with one key each (training data for actions)", per_set(stage_label))
    stage_parser("merge", "combine all analysed sets into the match stat sheet", cmd_merge, sets_opt=False)

    w = sub.add_parser("web", help="web UI: add videos, run, label, read the sheets next to the video")
    w.add_argument("--host", default="0.0.0.0")
    w.add_argument("--port", type=int, default=8000)
    w.set_defaults(fn=lambda a: __import__("theia.web", fromlist=["main"]).main(a.host, a.port))

    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
