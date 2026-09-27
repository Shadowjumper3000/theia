"""Contact sheets of touch candidates, for labelling by eye (a person or a vision model).

Each candidate becomes one row: a small full-court thumbnail at the contact moment (who is
where, which side of the net) and four crops around the ball at -0.33 s, -0.13 s, 0 s and
+0.2 s (the motion of the touch). Three rows per sheet. index.csv maps sheet rows to frames.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

OFFSETS_S = (-0.33, -0.13, 0.0, 0.2)
CROP_W, CROP_H = 640, 440  # region around the ball in the original frame
CELL_W, CELL_H = 330, 227
THUMB_W = 404
ROWS = 3


def _ball_xy(v) -> tuple[float, float] | None:
    if isinstance(v, str) and v.startswith("("):
        x, y = (float(t) for t in v.strip("()").split(","))
        return x, y
    return None


def _crop(img: np.ndarray, cx: float, cy: float) -> np.ndarray:
    H, W = img.shape[:2]
    x0 = int(np.clip(cx - CROP_W / 2, 0, W - CROP_W))
    y0 = int(np.clip(cy - CROP_H * 0.45, 0, H - CROP_H))
    c = img[y0:y0 + CROP_H, x0:x0 + CROP_W].copy()
    cv2.circle(c, (int(cx - x0), int(cy - y0)), 26, (0, 0, 255), 2)
    return cv2.resize(c, (CELL_W, CELL_H))


def make_sheets(video: str | Path, candidates: pd.DataFrame, fps: float, out_dir: Path) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    cands = candidates.sort_values("frame").reset_index(drop=True)
    need: dict[int, list[tuple[int, int]]] = {}
    for i, c in cands.iterrows():
        for k, off in enumerate(OFFSETS_S):
            need.setdefault(int(c.frame + round(off * fps)), []).append((i, k))
    frames = sorted(need)
    tiles: dict[int, dict[int, np.ndarray]] = {i: {} for i in cands.index}
    thumbs: dict[int, np.ndarray] = {}
    cap = cv2.VideoCapture(str(video))
    pos = frames[0] if frames else 0
    cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
    for f in frames:
        while pos < f:  # decode forward; seeking HEVC is slow and imprecise
            cap.grab()
            pos += 1
        ok, img = cap.read()
        pos += 1
        if not ok:
            break
        for i, k in need[f]:
            xy = _ball_xy(cands.loc[i, "image_xy"]) or (img.shape[1] / 2, img.shape[0] / 2)
            tiles[i][k] = _crop(img, *xy)
            if k == 2:
                t = cv2.resize(img, (THUMB_W, CELL_H))
                bx, by = xy[0] * THUMB_W / img.shape[1], xy[1] * CELL_H / img.shape[0]
                cv2.circle(t, (int(bx), int(by)), 9, (0, 0, 255), 2)
                thumbs[i] = t
    cap.release()

    rows, index = [], []
    for i, c in cands.iterrows():
        cells = [thumbs.get(i, np.zeros((CELL_H, THUMB_W, 3), np.uint8))]
        cells += [tiles[i].get(k, np.zeros((CELL_H, CELL_W, 3), np.uint8)) for k in range(len(OFFSETS_S))]
        row = np.hstack(cells)
        t = c.frame / fps
        label = f"#{i}  t={int(t // 60)}:{t % 60:04.1f}"
        cv2.rectangle(row, (0, 0), (260, 30), (0, 0, 0), -1)
        cv2.putText(row, label, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        for k, off in enumerate(OFFSETS_S):
            x = THUMB_W + k * CELL_W
            cv2.putText(row, f"{off:+.2f}s", (x + 6, CELL_H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        rows.append(row)
        index.append({"candidate": i, "frame": int(c.frame), "time_s": round(t, 2),
                      "sheet": len(rows) - 1 >= 0 and (len(rows) - 1) // ROWS + 1, "row": (len(rows) - 1) % ROWS + 1})
    for s in range(0, len(rows), ROWS):
        block = rows[s:s + ROWS]
        sep = np.full((6, block[0].shape[1], 3), 255, np.uint8)
        sheet = np.vstack([x for r in block for x in (r, sep)][:-1])
        cv2.imwrite(str(out_dir / f"sheet_{s // ROWS + 1:04d}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    idx = pd.DataFrame(index)
    idx.to_csv(out_dir / "index.csv", index=False)
    return idx
