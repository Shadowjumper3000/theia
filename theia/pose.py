"""Body keypoints around candidate ball contacts.

Pose runs only in short windows around contacts found by a first analysis pass, so it
adds little to the runtime. It answers two questions the ball trajectory alone can't:
whose hands were at the ball (depth ambiguity: from a low camera the ball passes "through"
several players in the image), and what kind of touch it was (overhead = set / attack /
block / serve; forearm platform = reception / dig).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .settings import Settings

NOSE, L_SH, R_SH, L_WR, R_WR, L_HIP, R_HIP, L_ANK, R_ANK = 0, 5, 6, 9, 10, 11, 12, 15, 16
KP_COLS = [f"k{i}{c}" for i in range(17) for c in "xyc"]


def contact_frames(contacts: pd.DataFrame, fps: float, s: Settings) -> list[int]:
    w = int(round(s.pose_window_s * fps))
    frames = set()
    for f in contacts.loc[contacts.kind.isin(["player", "other"]), "frame"]:
        frames.update(range(int(f) - w, int(f) + w + 1))
    return sorted(frames)


def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU matrix between box sets (n,4) and (m,4)."""
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def run_pose(video: str | Path, out_dir: str | Path, frames: list[int], dets: pd.DataFrame,
             s: Settings, device: str = "cpu") -> Path:
    """Pose on the given frames; keypoints are attached to the tracked boxes by IoU."""
    from .detect import load_model

    out = Path(out_dir) / "pose.csv"
    cap = cv2.VideoCapture(str(video))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    model, imgsz = load_model(s.pose_weights, device, (H, W), s.pose_imgsz, task="pose")
    by_frame = {f: g for f, g in dets.groupby("frame")}
    rows = []
    pos = -1
    for f in frames:
        if f not in by_frame:
            continue
        if f != pos + 1:
            if 0 < f - pos - 1 <= 90:  # short hop: decoding forward beats seeking
                for _ in range(f - pos - 1):
                    cap.grab()
            else:
                cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, frame = cap.read()
        pos = f
        if not ok:
            break
        res = model.predict(frame, imgsz=imgsz, conf=0.25, device=device, verbose=False)[0]
        if res.keypoints is None or len(res.boxes) == 0:
            continue
        pboxes = res.boxes.xyxy.cpu().numpy()
        kps = res.keypoints.data.cpu().numpy()  # (n, 17, 3)
        tracked = by_frame[f]
        iou = _iou(tracked[["x1", "y1", "x2", "y2"]].to_numpy(), pboxes)
        used = set()
        for ti in np.argsort(-iou.max(axis=1)):
            pj = int(np.argmax(iou[ti]))
            if iou[ti, pj] < 0.3 or pj in used:
                continue
            used.add(pj)
            rows.append([f, int(tracked.track_id.iloc[ti]), *kps[pj].reshape(-1).tolist()])
    cap.release()
    pd.DataFrame(rows, columns=["frame", "track_id", *KP_COLS]).to_csv(out, index=False)
    print(f"pose: {len(rows)} player poses on {len(frames)} frames")
    return out


def load_pose(path: str | Path) -> dict[tuple[int, int], np.ndarray]:
    path = Path(path)
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    kp = df[KP_COLS].to_numpy().reshape(-1, 17, 3)
    return {(int(f), int(t)): k for f, t, k in zip(df.frame, df.track_id, kp)}


def hand_distance(kp: np.ndarray, ball_xy, box_h: float, min_conf: float = 0.3) -> float:
    """Distance from the ball to the nearer visible wrist, in box heights (inf if no wrist)."""
    wr = kp[[L_WR, R_WR]]
    wr = wr[wr[:, 2] >= min_conf]
    if len(wr) == 0:
        return np.inf
    return float(np.min(np.hypot(wr[:, 0] - ball_xy[0], wr[:, 1] - ball_xy[1])) / max(box_h, 1.0))


def touch_style(kp: np.ndarray, box_h: float, min_conf: float = 0.3) -> str | None:
    """'overhead' (hands above the head), 'platform' (forearms together, low) or None."""
    ok = kp[:, 2] >= min_conf
    if not (ok[L_WR] or ok[R_WR]) or not (ok[L_SH] or ok[R_SH]):
        return None
    wrists = kp[[i for i in (L_WR, R_WR) if ok[i]], :2]
    shoulder_y = np.mean([kp[i, 1] for i in (L_SH, R_SH) if ok[i]])
    head_y = kp[NOSE, 1] if ok[NOSE] else shoulder_y - 0.1 * box_h
    if (wrists[:, 1] < head_y).any():
        return "overhead"
    if len(wrists) == 2 and (wrists[:, 1] > shoulder_y + 0.1 * box_h).all() \
            and np.hypot(*(wrists[0] - wrists[1])) < 0.15 * box_h:
        return "platform"
    return None
