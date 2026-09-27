"""theia: volleyball video -> player/ball tracking, bird's-eye map, box score.

  theia calibrate game.mp4 -o court.json       # click court corners once per camera position
  theia run game.mp4 --court court.json -o out # detect + analyze + render
  theia analyze out --court court.json         # re-run the cheap stages after tuning settings
  theia roster out --court court.json          # name the player slots by hand (roster.png / roster.json)
  theia merge out_set1 out_set2 -o match       # one stat sheet over several segments

Times accept frames (1500), m:ss (8:27) or h:mm:ss.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from .court import Court, calibrate_interactive
from .settings import Settings


def _to_frame(value: str | None, video: str) -> int | None:
    """'1500' -> frame 1500, '8:27' / '1:08:27' -> frame at that time."""
    if value is None:
        return None
    if ":" not in value:
        return int(value)
    secs = 0.0
    for part in value.split(":"):
        secs = secs * 60 + float(part)
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    return int(round(secs * fps))


def _frame(video: str, idx: int):
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"cannot read frame {idx} of {video}")
    return frame


def cmd_calibrate(args):
    frame = _frame(args.video, _to_frame(args.frame, args.video))
    court = calibrate_interactive(frame)
    court.save(args.output)
    preview = Path(args.output).with_suffix(".png")
    cv2.imwrite(str(preview), court.draw_overlay(frame))
    print(f"saved {args.output} (mean error {court.reprojection_error():.2f} m); check the overlay in {preview}")


def cmd_detect(args):
    from .detect import detect_video

    s = Settings.load(args.settings)
    court = Court.load(args.court) if getattr(args, "court", None) else None
    detect_video(args.video, args.out, s, start=_to_frame(args.start, args.video), end=_to_frame(args.end, args.video),
                 ocr=not args.no_ocr, ball_weights=args.ball_weights, device=args.device, court=court)


def cmd_analyze(args):
    from .analyze import analyze, save, summary

    a = analyze(args.out, Court.load(args.court), Settings.load(args.settings))
    save(a, args.out)
    print(summary(a))
    print(a.stats.to_string(index=False))
    return a


def cmd_render(args, a=None):
    from .analyze import analyze
    from .render import render

    if a is None:
        a = analyze(args.out, Court.load(args.court), Settings.load(args.settings))
    path = render(a.meta["video"], a, Path(args.out) / "birdseye.mp4", side_by_side=not args.map_only)
    print(f"wrote {path}")


def cmd_pose(args):
    """Pose around the contacts found by an analysis pass, then re-analyse with it."""
    import pandas as pd

    from .analyze import analyze
    from .pose import contact_frames, run_pose

    s = Settings.load(args.settings)
    court = Court.load(args.court)
    a = analyze(args.out, court, s)
    contacts = pd.read_csv(Path(args.out) / "contacts.csv") if (Path(args.out) / "contacts.csv").exists() else \
        pd.DataFrame([vars(c) for c in a.contacts])
    frames = contact_frames(contacts, a.meta["fps"], s)
    run_pose(a.meta["video"], args.out, frames, pd.read_csv(Path(args.out) / "detections.csv"), s, args.device)


def cmd_roster(args):
    from .analyze import analyze
    from .roster import make_roster

    a = analyze(args.out, Court.load(args.court), Settings.load(args.settings))
    sheet, js = make_roster(a.meta["video"], a, args.out)
    print(f"open {sheet}, write each slot's jersey number (or a name) into {js}, then re-run analyze")


def cmd_merge(args):
    import pandas as pd

    from .stats import merge_stats

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stats = merge_stats([pd.read_csv(Path(d) / "stats.csv") for d in args.dirs])
    rallies = []
    for i, d in enumerate(args.dirs, 1):
        r = pd.read_csv(Path(d) / "rallies.csv")
        r.insert(0, "segment", i)
        rallies.append(r)
    rallies = pd.concat(rallies, ignore_index=True)
    stats.to_csv(out / "stats.csv", index=False)
    rallies.to_csv(out / "rallies.csv", index=False)
    with pd.ExcelWriter(out / "stats.xlsx") as xl:
        stats.to_excel(xl, sheet_name="players", index=False)
        rallies.to_excel(xl, sheet_name="rallies", index=False)
    print(stats.to_string(index=False))


def cmd_run(args):
    cmd_detect(args)
    cmd_analyze(args)  # first pass: finds the contacts pose should look at
    if not args.no_pose:
        cmd_pose(args)
    a = cmd_analyze(args)
    cmd_render(args, a)


def main(argv=None):
    p = argparse.ArgumentParser(prog="theia", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("calibrate", help="click court keypoints to build the image->court mapping")
    c.add_argument("video")
    c.add_argument("-o", "--output", default="court.json")
    c.add_argument("--frame", default="0", help="frame or time (8:30) to calibrate on")
    c.set_defaults(fn=cmd_calibrate)

    def common(sp, video=True):
        if video:
            sp.add_argument("video")
        sp.add_argument("-o", "--out", default="out", help="output/cache directory")
        sp.add_argument("--settings", help="JSON file overriding Settings fields")

    def detect_opts(sp):
        sp.add_argument("--start", default="0", help="first frame or time, e.g. 8:55")
        sp.add_argument("--end", help="stop before this frame or time, e.g. 8:27")
        sp.add_argument("--no-ocr", action="store_true", help="skip jersey number OCR (much faster)")
        sp.add_argument("--ball-weights", help="YOLO weights fine-tuned on volleyballs (recommended)")
        sp.add_argument("--device", default="cpu", help="cpu, intel:cpu / intel:gpu (OpenVINO, fastest on Intel laptops), cuda:0, mps")

    def render_opts(sp):
        sp.add_argument("--map-only", action="store_true", help="bird's-eye map without the source video")

    d = sub.add_parser("detect", help="stage 1: detection, tracking, OCR (slow, cached)")
    common(d)
    detect_opts(d)
    d.add_argument("--court", help="calibration; enables the far-court detection band")
    d.set_defaults(fn=cmd_detect)

    a = sub.add_parser("analyze", help="stage 2: rallies and stats from cached detections")
    common(a, video=False)
    a.add_argument("out_dir", nargs="?", help="same as -o")
    a.add_argument("--court", required=True)
    a.set_defaults(fn=cmd_analyze)

    r = sub.add_parser("render", help="stage 3: bird's-eye video")
    common(r, video=False)
    r.add_argument("out_dir", nargs="?", help="same as -o")
    r.add_argument("--court", required=True)
    render_opts(r)
    r.set_defaults(fn=cmd_render)

    po = sub.add_parser("pose", help="body keypoints around ball contacts (improves who-touched-it and action types)")
    common(po, video=False)
    po.add_argument("out_dir", nargs="?", help="same as -o")
    po.add_argument("--court", required=True)
    po.add_argument("--device", default="cpu")
    po.set_defaults(fn=cmd_pose)

    ro = sub.add_parser("roster", help="contact sheet of player slots + roster.json to name them by hand")
    common(ro, video=False)
    ro.add_argument("out_dir", nargs="?", help="same as -o")
    ro.add_argument("--court", required=True)
    ro.set_defaults(fn=cmd_roster)

    mg = sub.add_parser("merge", help="combine stats of several analysed segments (e.g. both halves)")
    mg.add_argument("dirs", nargs="+", help="output directories of analysed segments")
    mg.add_argument("-o", "--out", default="match")
    mg.set_defaults(fn=cmd_merge)

    run = sub.add_parser("run", help="all stages")
    common(run)
    run.add_argument("--court", required=True)
    detect_opts(run)
    render_opts(run)
    run.add_argument("--no-pose", action="store_true", help="skip the pose pass")
    run.set_defaults(fn=cmd_run)

    args = p.parse_args(argv)
    if getattr(args, "out_dir", None):
        args.out = args.out_dir
    args.fn(args)


if __name__ == "__main__":
    main()
