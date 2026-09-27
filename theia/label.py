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

ACTIONS = {"s": "serve", "r": "reception", "t": "set", "a": "attack", "b": "block", "d": "dig", "f": "free-ball"}
FAR = {"1": "serve", "2": "reception", "3": "set", "4": "attack", "5": "block", "6": "dig", "7": "free-ball"}
# letters = team A (near the camera), digits = team B (far side): one key per touch.
# (Shift+letter does not reach an OpenCV window on every desktop, so no modifiers.)
KEYS = {ord(k): (v, "A") for k, v in ACTIONS.items()} | {ord(k): (v, "B") for k, v in FAR.items()}
KEYS |= {ord("n"): ("no-touch", None), ord("z"): ("point", "A"), ord("x"): ("point", "B")}
HELP = ("near team: s serve r reception t set a attack b block d dig f free-ball   far team: 1-7 same order   "
        "n not a touch   z/x point to near/far team   k skip to next rally   space pause   backspace undo   Esc quit")
LEGEND = [
    "NEAR TEAM (letters)          FAR TEAM (numbers)",
    "  S serve     R reception      1 serve    2 reception",
    "  T set       A attack         3 set      4 attack",
    "  B block     D dig            5 block    6 dig",
    "  F free ball                  7 free ball",
    "NOT A TOUCH / RALLY END",
    "  N  not a touch (bounce, toss, dead ball)",
    "  Z  point won by near team   X  by far team",
    "CONTROL",
    "  K  skip to next rally (dead time)",
    "  Space pause   Backspace undo   Esc save+quit",
    "Red frame = the moment to judge; red circle = ball",
]


def _legend(img: np.ndarray, status: str) -> None:
    """Key legend in the top-left corner on a dark panel, plus the current item's status."""
    lines = [status, ""] + LEGEND
    scale, lh = 0.8, 34
    w = int(max(cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)[0][0] for t in lines)) + 30
    h = lh * len(lines) + 20
    roi = img[0:h, 0:w]
    roi[:] = (roi * 0.25).astype(img.dtype)
    for k, t in enumerate(lines):
        color = (0, 255, 255) if k == 0 else (120, 220, 255) if t.startswith(("NEAR", "NOT", "CONTROL")) \
            else (255, 255, 255)
        cv2.putText(img, t, (15, 35 + k * lh), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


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
    todo = contacts[~contacts.frame.isin(done.frame)].sort_values("frame")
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
                if f == c.frame and isinstance(c.get("image_xy"), str):  # where the ball changed direction
                    bx, by = (float(v) for v in c.image_xy.strip("()").split(","))
                    cv2.circle(vis, (int(bx), int(by)), 28, (0, 0, 255), 3)
                if boxes is not None and (c.frame, c.player_id) in boxes.index:
                    b = boxes.loc[(c.frame, c.player_id)]
                    b = b.iloc[0] if isinstance(b, pd.DataFrame) else b
                    cv2.rectangle(vis, (int(b.x1), int(b.y1)), (int(b.x2), int(b.y2)), (0, 255, 255), 3)
                if f == c.frame:  # flash the contact frame
                    cv2.rectangle(vis, (0, 0), (vis.shape[1] - 1, vis.shape[0] - 1), (0, 0, 255), 12)
                guess = f"detected: {c.player_id} (team {team})" if isinstance(c.get("player_id"), str) else f"{c.kind}"
                paused_txt = "  PAUSED" if paused else ""
                _legend(vis, f"{i + 1}/{len(todo)}   t = {int(c.frame / fps) // 60}:{c.frame / fps % 60:04.1f}   {guess}{paused_txt}")
                cv2.imshow(win, vis)
                key = cv2.waitKey(int(1000 / fps) * (3 if f == c.frame else 1)) & 0xFF
                if key == 27:  # Esc: stop (everything so far is already saved)
                    raise KeyboardInterrupt
                if key == ord(" "):
                    paused = not paused
                elif key == 8 and rows:  # backspace: redo the previous one
                    rows.pop()
                    i = max(0, i - 2)
                    label = "__undo__"
                elif key == ord("k") and "window" in todo:  # dead time: skip the rest of this stretch
                    label, team = "__skip__", None
                elif key in KEYS:
                    label, team = KEYS[key]
                if not paused:
                    k += 1
            if label == "__skip__":
                same = todo.index[(todo.index >= i) & (todo.window == c.window)]
                for j in same:
                    rows.append({"frame": int(todo.loc[j, "frame"]), "time_s": round(todo.loc[j, "frame"] / fps, 2),
                                 "label": "skipped", "team": None, "player_id": None})
                pd.DataFrame(rows).to_csv(out_csv, index=False)
                i = int(same.max()) + 1
                continue
            if label != "__undo__":
                rows.append({"frame": int(c.frame), "time_s": round(c.frame / fps, 2), "label": label, "team": team,
                             "player_id": c.get("player_id")})
                pd.DataFrame(rows).to_csv(out_csv, index=False)
            i += 1
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyWindow(win)
    print(f"saved {len(rows)} labels to {out_csv}")
    return out_csv


def fix_teams(video: str | Path, labels_csv: Path, fps: float, window_s: float = 0.8) -> Path:
    """Second pass over already labelled touches: press N (near) or F (far) to set the team."""
    from .court import _use_x11_for_opencv_windows

    _use_x11_for_opencv_windows()
    lab = pd.read_csv(labels_csv)
    todo = lab.index[~lab.label.isin(["no-touch", "skipped", "point"])]
    cap = cv2.VideoCapture(str(video))
    win = "theia fix teams  (N near team   F far team   Space pause   Backspace back   Esc save+quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1600, 900)
    half = int(window_s * fps)
    k = 0
    try:
        while k < len(todo):
            i = todo[k]
            clip = _clip(cap, int(lab.loc[i, "frame"]), half)
            j, paused, done = 0, False, False
            while not done:
                f, frame = clip[j % len(clip)]
                vis = frame.copy()
                if f == lab.loc[i, "frame"]:
                    cv2.rectangle(vis, (0, 0), (vis.shape[1] - 1, vis.shape[0] - 1), (0, 0, 255), 12)
                _legend_lines(vis, [f"{k + 1}/{len(todo)}   {lab.loc[i, 'label']}   now: team {lab.loc[i, 'team']}",
                                    "", "N  near team touched it", "F  far team touched it",
                                    "Space pause   Backspace back   Esc save+quit"])
                cv2.imshow(win, vis)
                key = cv2.waitKey(int(1000 / fps) * (3 if f == lab.loc[i, "frame"] else 1)) & 0xFF
                if key == 27:
                    raise KeyboardInterrupt
                if key == ord(" "):
                    paused = not paused
                elif key in (ord("n"), ord("f")):
                    lab.loc[i, "team"] = "A" if key == ord("n") else "B"
                    lab.to_csv(labels_csv, index=False)
                    k, done = k + 1, True
                elif key == 8:
                    k, done = max(0, k - 1), True
                if not paused:
                    j += 1
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyWindow(win)
    return labels_csv


def _legend_lines(img: np.ndarray, lines: list[str]) -> None:
    scale, lh = 0.9, 38
    w = int(max(cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)[0][0] for t in lines)) + 30
    roi = img[0:lh * len(lines) + 20, 0:w]
    roi[:] = (roi * 0.25).astype(img.dtype)
    for k, t in enumerate(lines):
        cv2.putText(img, t, (15, 38 + k * lh), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 255, 255) if k == 0 else (255, 255, 255), 2,
                    cv2.LINE_AA)
