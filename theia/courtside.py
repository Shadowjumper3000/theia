"""Which side of the net played the ball, from the court calibration instead of the picture of one camera position.

`touch`: how large the ball looks says how far from the camera it is, so where along its line of sight, so on which
side of the net. The feet of the players do not: seen from behind an end, people of both halves overlap the ball
(on the tuning touches the feet named the right half 57% of the time, the ball's size 86%).
`serve`: a person behind a baseline with the ball just before a rally names the serving side.
Side 1.0 = the half nearer the camera (team A before side changes), 0.0 = the far half. Used by actions.decode_touches.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .ball3d import camera_from_court
from .court import LENGTH, NET_X, WIDTH, Court, _undistort
from .paths import models_root
from .who import BOX, DET_CONF, IMGSZ, courts_of, in_play, in_reach

BALL_M = 0.21  # diameter of a volleyball
SIZE_AT = (-6, -4, -2, 0, 2, 4, 6)  # frames around a touch at which the ball is measured (the median counts)
BG_AT = (-12, -8, 8, 12)  # frames around each of those that show what is behind the ball
CROP = 40  # half the window around the ball, pixels
NET_M = 2.0  # this far from the net is as sure as it gets; at the net itself nothing is known
MAX_W = 0.95  # the model keeps a little say
BEHIND_M = 0.3  # past the end line by this much: a server
SERVE_LOOK_S = (2.5, 2.0, 1.5, 1.0, 0.5, 0.0)  # before the first touch of a rally
SERVE_REACH = 0.25  # box heights: the server holds or hits the ball
SERVE_P = 0.95


def ball_diameter(window, offsets) -> float | None:
    """Ball diameter in pixels. `window(k, g)` is frame g cut out around where the ball is k frames from the touch,
    `offsets` the k at which a ball was found. What differs from the other frames in the middle of the window is the
    ball; its short side is taken, which motion blur does not stretch."""
    sizes = []
    for k in offsets:
        behind = np.median([window(k, k + d) for d in BG_AT], axis=0)
        moved = (np.abs(window(k, k) - behind).max(axis=2) > 30).astype(np.uint8)
        moved = cv2.morphologyEx(moved, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        _, labels, stats, centres = cv2.connectedComponentsWithStats(moved)
        here = [i for i in range(1, len(stats)) if np.hypot(*(centres[i] - CROP)) < 12 and stats[i, 4] > 20]
        if not here:
            continue
        blob = np.argwhere(labels == max(here, key=lambda i: stats[i, 4]))[:, ::-1].astype(np.float32)
        w, h = cv2.minAreaRect(blob)[1]
        if max(w, h) < 70:  # longer than this is a person or a shadow, not the ball
            sizes.append(min(w, h) + 1)
    return float(np.median(sizes)) if sizes else None


def feet_hidden(boxes: np.ndarray, i: int) -> bool:
    """A nearer person covers the bottom of box i, so its feet are lower than the box says."""
    x1, _, x2, y2 = boxes[i]
    mid = (x1 + x2) / 2
    return any(j != i and b[0] <= mid <= b[2] and b[1] < y2 < b[3] for j, b in enumerate(boxes))


class CourtSides:
    """Ball sizes and person boxes are measured only at the frames asked for and cached in `cache`."""

    def __init__(self, video: str, court: Court, balls: pd.DataFrame, fps: float, cache: Path):
        self.video, self.court, self.fps = video, court, fps
        self.track = balls.groupby("frame")[["x", "y"]].first()
        self.cam = camera_from_court(court)
        self.eye = -self.cam.Rt[:, :3].T @ self.cam.Rt[:, 3]
        # the fitted pose may be point-mirrored: then lines of sight come out backwards
        self.ahead = 1.0 if (self.cam.Rt @ [NET_X, WIDTH / 2, 0, 1])[2] > 0 else -1.0
        # which half is nearer comes from where the camera is, not from how the corners were numbered.
        # shortcut: a camera level with the net has no near half; the x=0 end is taken there.
        self.near = 2 if self.eye[0] > NET_X else 1
        self.people_csv, self.size_csv = Path(cache) / "court_people.csv", Path(cache) / "court_ball_size.csv"
        self.people: dict[int, np.ndarray] = {}
        self.sizes: dict[int, float] = {}
        # shortcut: keyed by frame number alone; remove the two files if a set's video or ball pass is redone
        if self.people_csv.exists():
            for f, g in pd.read_csv(self.people_csv).groupby("frame"):
                self.people[int(f)] = g.dropna()[BOX].to_numpy(float)
        if self.size_csv.exists():
            self.sizes = {int(r.frame): r.diameter for r in pd.read_csv(self.size_csv).itertuples()}
        self.det = self.cap = None

    def _frames(self, first: int, count: int) -> list:
        """`count` frames from `first` on, None past the end."""
        if self.cap is None:
            self.cap = cv2.VideoCapture(str(self.video))
        pos = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))
        if not 0 <= first - pos < 60:  # decoding forward is cheaper than seeking over short gaps
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, first)
            pos = first
        for _ in range(first - pos):
            self.cap.grab()
        return [self.cap.read()[1] for _ in range(count)]

    def _append(self, path: Path, rows: list, columns: list) -> None:
        pd.DataFrame(rows, columns=columns).to_csv(path, mode="a", header=not path.exists(), index=False)

    def _measure(self, frame: int) -> float | None:
        at = {k: self.track.loc[frame + k].to_numpy(int) for k in SIZE_AT if frame + k in self.track.index}
        first = max(0, frame + SIZE_AT[0] + BG_AT[0])
        imgs = self._frames(first, frame + SIZE_AT[-1] + BG_AT[-1] + 1 - first)

        def window(k, g):  # k, g: offsets from the touch
            img = imgs[max(frame + g - first, 0)]
            if img is None:  # past the end of the video
                img = imgs[frame + k - first]
            x, y = at[k]
            pad = cv2.copyMakeBorder(img, CROP, CROP, CROP, CROP, cv2.BORDER_CONSTANT)
            return pad[y:y + 2 * CROP, x:x + 2 * CROP].astype(np.int16)

        return ball_diameter(window, [k for k in at if imgs[frame + k - first] is not None])

    def diameter(self, frame: int) -> float | None:
        if frame not in self.sizes:
            d = self._measure(frame)
            self.sizes[frame] = np.nan if d is None else d
            self._append(self.size_csv, [[frame, self.sizes[frame]]], ["frame", "diameter"])
        d = self.sizes[frame]
        return None if np.isnan(d) else float(d)

    def ball_point(self, frame: int) -> np.ndarray | None:
        """(x, y, height) of the ball in court metres; None where it is not seen or cannot be measured."""
        d = self.diameter(frame) if frame in self.track.index else None
        if d is None:
            return None
        u, v = _undistort(self.track.loc[frame].to_numpy(float)[None], self.court.image_size, self.court.k1)[0]
        ray = self.cam.Rt[:, :3].T @ np.linalg.solve(self.cam.K, [u, v, 1.0])
        # shortcut: the focal length comes from the court fit; a poor calibration shifts every distance
        return self.eye + self.ahead * ray / np.linalg.norm(ray) * self.cam.K[0, 0] * BALL_M / d

    def _side(self, x: float) -> float:
        return float((x < NET_X) == (self.near == 1))

    def touch(self, frame: int) -> tuple[float, float]:
        """(side, sureness 0..1) of the ball at a touch."""
        p = self.ball_point(int(frame))
        if p is None or p[0] == NET_X:
            return 0.5, 0.0
        return self._side(p[0]), float(MAX_W * min(abs(p[0] - NET_X) / NET_M, 1.0))

    def _boxes(self, f: int) -> np.ndarray:
        if f not in self.people:
            if self.det is None:
                from ultralytics import YOLO

                self.det = YOLO(str(models_root() / "yolo11s.pt"))
            img = self._frames(f, 1)[0]
            boxes = np.empty((0, 4))
            if img is not None:
                res = self.det.predict(img, imgsz=IMGSZ, classes=[0], conf=DET_CONF, verbose=False)[0].boxes
                boxes = res.xyxy.cpu().numpy().reshape(-1, 4)
            self.people[f] = boxes
            self._append(self.people_csv, [[f, *b] for b in boxes] or [[f] + [np.nan] * 4], ["frame", *BOX])
        return self.people[f]

    def serve(self, first_frame: int, after_frame: int = -1) -> float | None:
        """P(the near side serves) from a person behind a baseline with the ball shortly before a rally's first
        touch; None when nobody is seen there, or somebody at both ends."""
        sides = set()
        for s in SERVE_LOOK_S:
            f = int(first_frame - s * self.fps)
            if f <= after_frame or f not in self.track.index:
                continue
            ball = tuple(self.track.loc[f])
            boxes = self._boxes(f)
            there = in_play(boxes, self.court)
            for i, b in enumerate(boxes):
                if not (there[i] and in_reach(b, ball, SERVE_REACH)):
                    continue
                x = self.court.to_court([[(b[0] + b[2]) / 2, b[3]]])[0][0]
                # hidden feet are nearer the camera than the box says: that cannot take a near server back onto the court
                if (x < -BEHIND_M or x > LENGTH + BEHIND_M) and (self._side(x) or not feet_hidden(boxes, i)):
                    sides.add(self._side(x))
        if len(sides) != 1:
            return None
        return SERVE_P if sides.pop() else 1 - SERVE_P

    def close(self) -> None:
        if self.cap is not None:
            self.cap.release()


class MovedSides:
    """CourtSides of a set filmed from more than one position: each frame goes to the calibration in force then."""

    def __init__(self, parts: list[tuple[int, CourtSides]]):
        self.parts = parts  # (first frame, sides), in order

    def _at(self, frame: int) -> CourtSides:
        return next((c for first, c in reversed(self.parts) if frame >= first), self.parts[0][1])

    def touch(self, frame: int) -> tuple[float, float]:
        return self._at(frame).touch(frame)

    def serve(self, first_frame: int, after_frame: int = -1) -> float | None:
        return self._at(first_frame).serve(first_frame, after_frame)

    def close(self) -> None:
        for _, c in self.parts:
            c.close()


def for_set(game, sid: str, fps: float) -> CourtSides | MovedSides | None:
    """The court cue of one set; None without a calibration or without its video (nothing changes then)."""
    courts, video = courts_of(game, sid, fps), game.video_for(sid)
    if courts is None:
        return None
    if not Path(video).exists():
        print(f"[{sid}] calibrated, but its video is missing: team from the model alone")
        return None
    work = game.set(sid).work
    balls = pd.read_csv(work / "balls_vballnet.csv")
    spec = game.set_config(sid)["court"]
    starts = [int(s * fps) for s, _ in spec] if isinstance(spec, list) else [0]
    # the two cache files are keyed by frame and hold nothing that depends on the calibration, so all parts share them
    parts = [(f, CourtSides(video, courts(f), balls, fps, work)) for f in starts]
    return parts[0][1] if len(parts) == 1 else MovedSides(parts)
