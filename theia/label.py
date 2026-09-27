"""Keyboard labelling of ball touches, to build training data for an action classifier.

Loops a short clip around each candidate touch (the detected contacts of a set), with the
player the pipeline attributed it to boxed. One key press labels it; labels are appended to
input/<game>/<set>_touch_labels.csv, so labelling can stop and resume at any time.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

KEYS = {
    ord("s"): "serve", ord("r"): "reception", ord("t"): "set", ord("a"): "attack",
    ord("b"): "block", ord("d"): "dig", ord("f"): "free-ball", ord("n"): "no-touch",
}
HELP = ("s serve  r reception  t set  a attack  b block  d dig  f free-ball  n not a touch   "
        "1/2 team A/B touched it (if the box is wrong)   space pause   backspace undo   q quit")


def _clip(cap, center: int, half: int) -> list[tuple[int, np.ndarray]]:
    start = max(0, center - half)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    out = []
    for f in range(start, center + half + 1):
        ok, frame = cap.read()
        if not ok:
            break
        out.append((f, frame))
    return out


def label_touches(video: str | Path, contacts: pd.DataFrame, players: pd.DataFrame, out_csv: Path,
                  fps: float, window_s: float = 0.8) -> Path:
    from .court import _use_x11_for_opencv_windows

    _use_x11_for_opencv_windows()
    done = pd.read_csv(out_csv) if out_csv.exists() else pd.DataFrame(columns=["frame", "label", "team", "player_id"])
    todo = contacts[(contacts.kind == "player") & ~contacts.frame.isin(done.frame)].sort_values("frame")
    boxes = players.set_index(["frame", "player_id"])[["x1", "y1", "x2", "y2"]] if not players.empty else None
    cap = cv2.VideoCapture(str(video))
    win = "theia label  (" + HELP + ")"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1600, 900)
    half = int(window_s * fps)
    print(HELP)
    print(f"{len(todo)} touches to label ({len(done)} already done) -> {out_csv}")
    rows = done.to_dict("records")
    i = 0
    todo = todo.reset_index(drop=True)
    try:
        while i < len(todo):
            c = todo.iloc[i]
            clip = _clip(cap, int(c.frame), half)
            team = c.team
            k, paused, label = 0, False, None
            while label is None:
                f, frame = clip[k % len(clip)]
                vis = frame.copy()
                if boxes is not None and (c.frame, c.player_id) in boxes.index:
                    b = boxes.loc[(c.frame, c.player_id)]
                    b = b.iloc[0] if isinstance(b, pd.DataFrame) else b
                    cv2.rectangle(vis, (int(b.x1), int(b.y1)), (int(b.x2), int(b.y2)), (0, 255, 255), 3)
                if f == c.frame:  # flash the contact frame
                    cv2.rectangle(vis, (0, 0), (vis.shape[1] - 1, vis.shape[0] - 1), (0, 0, 255), 12)
                cv2.putText(vis, f"{i + 1}/{len(todo)}  t={c.frame / fps:.1f}s  detected: {c.player_id} (team {team})",
                            (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
                cv2.imshow(win, vis)
                key = cv2.waitKey(int(1000 / fps) * (3 if f == c.frame else 1)) & 0xFF
                if key == ord("q"):
                    raise KeyboardInterrupt
                if key == ord(" "):
                    paused = not paused
                elif key in (ord("1"), ord("2")):
                    team = "A" if key == ord("1") else "B"
                elif key == 8 and rows:  # backspace: redo the previous one
                    rows.pop()
                    i = max(0, i - 2)
                    label = "__undo__"
                elif key in KEYS:
                    label = KEYS[key]
                if not paused:
                    k += 1
            if label != "__undo__":
                rows.append({"frame": int(c.frame), "label": label, "team": team, "player_id": c.player_id})
                pd.DataFrame(rows).to_csv(out_csv, index=False)
            i += 1
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyWindow(win)
    print(f"saved {len(rows)} labels to {out_csv}")
    return out_csv
