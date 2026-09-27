"""Volleyball court geometry and image <-> court homography.

Court frame (metres): x runs along the length 0..18 with the net at x=9,
y runs across the width 0..9. Team A defends x < 9, team B defends x > 9.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

LENGTH = 18.0
WIDTH = 9.0
NET_X = 9.0
ATTACK_DIST = 3.0  # attack line distance from the net

# Keypoints offered during calibration, in click order: (label, where exactly to click, court xy).
# Labels assume the camera looks along the court from behind side A's endline, which is
# how most amateur footage is shot. From a side-on camera, "near" means side A's half.
# y=0 is the LEFT sideline as seen from the camera.
KEYPOINTS: list[tuple[str, str, tuple[float, float]]] = [
    ("NEAR endline x LEFT sideline",
     "Corner of the court closest to the camera, on the left.", (0.0, 0.0)),
    ("NEAR endline x RIGHT sideline",
     "Corner of the court closest to the camera, on the right.", (0.0, 9.0)),
    ("FAR endline x RIGHT sideline",
     "Back corner on the far side of the net, on the right.", (18.0, 9.0)),
    ("FAR endline x LEFT sideline",
     "Back corner on the far side of the net, on the left.", (18.0, 0.0)),
    ("CENTRE line x LEFT sideline",
     "Where the line under the net meets the left sideline (floor, below the net post side).", (9.0, 0.0)),
    ("CENTRE line x RIGHT sideline",
     "Where the line under the net meets the right sideline.", (9.0, 9.0)),
    ("NEAR attack line x LEFT sideline",
     "3 m line on the camera's side of the net, left end.", (6.0, 0.0)),
    ("NEAR attack line x RIGHT sideline",
     "3 m line on the camera's side of the net, right end.", (6.0, 9.0)),
    ("FAR attack line x LEFT sideline",
     "3 m line on the far side of the net, left end.", (12.0, 0.0)),
    ("FAR attack line x RIGHT sideline",
     "3 m line on the far side of the net, right end.", (12.0, 9.0)),
]

# Line segments for drawing the court, in court metres.
COURT_LINES: list[tuple[tuple[float, float], tuple[float, float]]] = [
    ((0, 0), (LENGTH, 0)),
    ((LENGTH, 0), (LENGTH, WIDTH)),
    ((LENGTH, WIDTH), (0, WIDTH)),
    ((0, WIDTH), (0, 0)),
    ((NET_X, 0), (NET_X, WIDTH)),
    ((NET_X - ATTACK_DIST, 0), (NET_X - ATTACK_DIST, WIDTH)),
    ((NET_X + ATTACK_DIST, 0), (NET_X + ATTACK_DIST, WIDTH)),
]


def side_of(x: float) -> str:
    return "A" if x < NET_X else "B"


def other(team: str) -> str:
    return "B" if team == "A" else "A"


def in_bounds(x: float, y: float, tol: float = 0.0) -> bool:
    """Ball touching the line is in, so the tolerance widens the court."""
    return -tol <= x <= LENGTH + tol and -tol <= y <= WIDTH + tol


@dataclass
class Court:
    """Image -> court mapping: optional radial lens undistortion, then a homography.

    Wide action-camera lenses (GoPro "Wide") bend straight court lines, which a plain
    homography can't represent. With 6+ clicked points the single radial coefficient
    k1 is fitted by minimising the homography's residual.
    """
    H: np.ndarray  # undistorted image -> court
    image_points: np.ndarray
    court_points: np.ndarray
    image_size: tuple[int, int] = (1920, 1080)  # (w, h)
    k1: float = 0.0

    @classmethod
    def from_points(cls, image_points, court_points, image_size=(1920, 1080), k1: float | None = None) -> "Court":
        img = np.asarray(image_points, dtype=np.float64).reshape(-1, 2)
        crt = np.asarray(court_points, dtype=np.float64).reshape(-1, 2)
        if len(img) < 4:
            raise ValueError("need at least 4 point correspondences")
        size = (int(image_size[0]), int(image_size[1]))
        if k1 is None:
            k1 = _fit_k1(img, crt, size) if len(img) >= 6 else 0.0
        H = _homography(_undistort(img, size, k1), crt)
        if H is None:
            raise ValueError("homography estimation failed (degenerate points?)")
        return cls(H, img, crt, size, float(k1))

    @property
    def H_inv(self) -> np.ndarray:
        return np.linalg.inv(self.H)

    def to_court(self, pts) -> np.ndarray:
        p = _undistort(np.asarray(pts, dtype=np.float64).reshape(-1, 2), self.image_size, self.k1)
        return cv2.perspectiveTransform(p.reshape(-1, 1, 2), self.H).reshape(-1, 2)

    def to_image(self, pts) -> np.ndarray:
        p = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
        return _distort(cv2.perspectiveTransform(p, self.H_inv).reshape(-1, 2), self.image_size, self.k1)

    def reprojection_error(self) -> float:
        """Mean error in metres of the clicked points after mapping to the court."""
        return float(np.linalg.norm(self.to_court(self.image_points) - self.court_points, axis=1).mean())

    def save(self, path: str | Path) -> None:
        pts = [
            {"court": c.tolist(), "image": i.tolist()}
            for c, i in zip(self.court_points, self.image_points)
        ]
        data = {"image_size": list(self.image_size), "k1": self.k1, "points": pts}
        Path(path).write_text(json.dumps(data, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "Court":
        data = json.loads(Path(path).read_text())
        pts = data["points"]
        return cls.from_points([p["image"] for p in pts], [p["court"] for p in pts],
                               data.get("image_size", (1920, 1080)), data.get("k1"))

    def draw_overlay(self, frame: np.ndarray, color=(0, 255, 255)) -> np.ndarray:
        out = frame.copy()
        for a, b in COURT_LINES:
            seg = np.linspace(a, b, 30)  # sample so lines follow the projection
            img = self.to_image(seg).round().astype(np.int32)
            cv2.polylines(out, [img], False, color, 2, cv2.LINE_AA)
        return out


def _use_x11_for_opencv_windows() -> None:
    """opencv-python's bundled Qt only ships the X11 (xcb) plugin, so on Wayland desktops
    that export QT_QPA_PLATFORM=wayland the window never opens. XWayland handles xcb."""
    if os.environ.get("WAYLAND_DISPLAY") and os.environ.get("DISPLAY"):
        os.environ["QT_QPA_PLATFORM"] = "xcb"
    for fonts in ("/usr/share/fonts/TTF", "/usr/share/fonts/truetype", "/usr/share/fonts"):
        if os.path.isdir(fonts):
            os.environ.setdefault("QT_QPA_FONTDIR", fonts)
            break


CALIBRATION_HELP = """
Court calibration
-----------------
Click where court lines cross, on the FLOOR, in the order shown at the top of the window.
  * Use the volleyball court lines (9 m x 18 m). In multi-sport halls they share the floor
    with other lines; the volleyball court is the one the net stands on.
  * Click the outer edge of a line intersection; lines belong to the area they bound.
  * Side A = the half nearest the camera. Keep it that way for every calibration of the
    same match so the stats of different camera positions merge.
  * 4 points minimum; click every point you can see. With 6+ the lens distortion of
    wide-angle cameras (GoPro) is corrected, which matters a lot.
  * After 4 points the fitted court is drawn in cyan: it should sit on the real lines.
    If it doesn't, undo (u) the bad click.
Keys: left click = place   s = skip (point not visible)   u = undo
      Enter = finish (>= 4 points)   Esc = abort
"""

_FONT = cv2.FONT_HERSHEY_SIMPLEX


def _text(img, text, org, scale=0.6, color=(255, 255, 255), thick=1):
    cv2.putText(img, text, org, _FONT, scale, color, thick, cv2.LINE_AA)


def _panel(img, x0, y0, x1, y1, alpha=0.65) -> None:
    """Darken a region so text on top stays readable over the video frame."""
    roi = img[y0:y1, x0:x1]
    roi[:] = (roi * (1 - alpha)).astype(img.dtype)


def _mini_court(img, origin, current: int | None, clicks) -> None:
    """Top-down sketch, camera at the bottom, showing where the current point is."""
    s = 11  # px per metre
    ox, oy = origin
    pad = 18
    w, h = int(WIDTH * s), int(LENGTH * s)
    cv2.rectangle(img, (ox - pad, oy - pad - 16), (ox + w + pad, oy + h + pad + 18), (30, 30, 30), -1)
    _text(img, "court (camera below)", (ox - pad + 4, oy - pad - 2), 0.45)

    def pt(x, y):
        return int(ox + y * s), int(oy + h - x * s)

    for p0, p1 in COURT_LINES:
        thick = 3 if p0[0] == p1[0] == NET_X else 1
        cv2.line(img, pt(*p0), pt(*p1), (220, 220, 220), thick, cv2.LINE_AA)
    _text(img, "net", (pt(NET_X, WIDTH)[0] + 3, pt(NET_X, WIDTH)[1] + 4), 0.4)
    _text(img, "A", (pt(3, 4.2)[0], pt(3, 4.2)[1]), 0.5, (120, 200, 255))
    _text(img, "B", (pt(15, 4.2)[0], pt(15, 4.2)[1]), 0.5, (120, 200, 255))
    status = {i: xy for i, xy in clicks}
    for i, (_, _, xy) in enumerate(KEYPOINTS):
        c = pt(*xy)
        if i == current:
            cv2.circle(img, c, 7, (0, 0, 255), -1)
            cv2.circle(img, c, 11, (0, 0, 255), 2)
        elif i in status:
            cv2.circle(img, c, 4, (0, 200, 0) if status[i] is not None else (120, 120, 120), -1)
        else:
            cv2.circle(img, c, 3, (200, 200, 200), 1)


def _magnifier(img, src, mouse, corner, size=220, zoom=4) -> None:
    if mouse is None:
        return
    mx, my = mouse
    r = size // (2 * zoom)
    H, W = src.shape[:2]
    x0, y0 = max(0, min(W - 2 * r, mx - r)), max(0, min(H - 2 * r, my - r))
    patch = cv2.resize(src[y0:y0 + 2 * r, x0:x0 + 2 * r], (size, size), interpolation=cv2.INTER_NEAREST)
    cx, cy = (mx - x0) * zoom, (my - y0) * zoom
    cv2.line(patch, (cx, 0), (cx, size), (0, 0, 255), 1)
    cv2.line(patch, (0, cy), (size, cy), (0, 0, 255), 1)
    X, Y = corner
    img[Y:Y + size, X:X + size] = patch
    cv2.rectangle(img, (X, Y), (X + size, Y + size), (255, 255, 255), 2)


def _try_fit(clicks, size) -> "Court | None":
    used = [(KEYPOINTS[i][2], xy) for i, xy in clicks if xy is not None]
    if len(used) < 4:
        return None
    try:
        return Court.from_points([u[1] for u in used], [u[0] for u in used], size)
    except (ValueError, cv2.error):
        return None


def calibrate_interactive(frame: np.ndarray) -> Court:
    """Click court keypoints on a frame; see CALIBRATION_HELP."""
    _use_x11_for_opencv_windows()
    print(CALIBRATION_HELP)
    clicks: list[tuple[int, tuple[float, float] | None]] = []  # (keypoint index, image xy or None if skipped)
    mouse: list[tuple[int, int] | None] = [None]
    win = "theia calibrate  (s=skip  u=undo  Enter=done  Esc=abort)"
    Hh, Ww = frame.shape[:2]
    ui = max(0.6, Ww / 1920)  # scale UI with resolution

    def on_mouse(event, x, y, *_):
        mouse[0] = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN and len(clicks) < len(KEYPOINTS):
            clicks.append((len(clicks), (float(x), float(y))))
            print(f"  {len(clicks):2d}. {KEYPOINTS[len(clicks) - 1][0]:<34} at ({x}, {y})")

    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, min(Ww, 1600), int(min(Ww, 1600) * Hh / Ww))
    cv2.setMouseCallback(win, on_mouse)
    try:
        while True:
            n = len(clicks)
            current = n if n < len(KEYPOINTS) else None
            placed = sum(xy is not None for _, xy in clicks)
            vis = frame.copy()

            court = _try_fit(clicks, (Ww, Hh))
            if court is not None:
                vis = court.draw_overlay(vis, color=(255, 255, 0))
            for idx, xy in clicks:
                if xy is not None:
                    c = (int(xy[0]), int(xy[1]))
                    cv2.drawMarker(vis, c, (0, 0, 255), cv2.MARKER_CROSS, 22, 2)
                    _text(vis, str(idx + 1), (c[0] + 10, c[1] - 10), 0.7 * ui, (0, 0, 255), 2)

            # instruction banner
            cv2.rectangle(vis, (0, 0), (Ww, int(92 * ui)), (0, 0, 0), -1)
            if current is not None:
                label, hint, xy = KEYPOINTS[current]
                req = f"need {4 - placed} more" if placed < 4 else "optional"
                _text(vis, f"Point {current + 1}/{len(KEYPOINTS)}: {label}   [court {xy[0]:g} m, {xy[1]:g} m]  ({req}, s = not visible)",
                      (12, int(34 * ui)), 0.85 * ui, (0, 255, 255), 2)
                _text(vis, hint, (12, int(70 * ui)), 0.65 * ui)
            else:
                _text(vis, "All points placed. Enter = save, u = undo last.", (12, int(34 * ui)), 0.85 * ui, (0, 255, 0), 2)

            # status panel
            _panel(vis, 0, int(92 * ui), int(560 * ui), int(560 * ui))
            y = int(125 * ui)
            status = {i: xy for i, xy in clicks}
            for i, (label, _, _) in enumerate(KEYPOINTS):
                mark, col = ("->", (0, 255, 255)) if i == current else \
                    ("ok", (0, 220, 0)) if status.get(i) is not None else \
                    ("--", (150, 150, 150)) if i in status else ("  ", (220, 220, 220))
                _text(vis, f"{mark} {i + 1:2d}. {label}", (12, y), 0.55 * ui, col, 1)
                y += int(26 * ui)
            y += int(10 * ui)
            if court is not None:
                err = court.reprojection_error()
                col = (0, 220, 0) if err < 0.15 else (0, 200, 255) if err < 0.4 else (0, 0, 255)
                _text(vis, f"fit error {err:.2f} m   lens k1 {court.k1:+.2f}", (12, y), 0.6 * ui, col, 2)
                y += int(26 * ui)
                if placed >= 5 and err >= 0.4:
                    _text(vis, "large error: a click is probably off -> u to undo", (12, y), 0.55 * ui, (0, 0, 255), 1)
                    y += int(26 * ui)
            if placed < 6:
                _text(vis, f"{placed} placed - 6+ corrects lens distortion", (12, y), 0.55 * ui, (200, 200, 200), 1)
            y += int(34 * ui)
            _text(vis, "left click = place   s = skip   u = undo", (12, y), 0.55 * ui)
            _text(vis, "Enter = done (4+ points)   Esc = abort", (12, y + int(24 * ui)), 0.55 * ui)

            _mini_court(vis, (Ww - int(WIDTH * 11) - 30, int(140 * ui)), current, clicks)
            if mouse[0] is not None:  # zoom box on the side away from the cursor so it never hides the target
                mx = mouse[0][0]
                _magnifier(vis, frame, mouse[0], (20 if mx > Ww / 2 else Ww - 250, Hh - 250))

            cv2.imshow(win, vis)
            key = cv2.waitKey(30) & 0xFF
            if key == 27:
                raise KeyboardInterrupt("calibration aborted")
            if key == ord("u") and clicks:
                clicks.pop()
                print("  undo")
            elif key == ord("s") and current is not None:
                clicks.append((current, None))
                print(f"  {current + 1:2d}. {KEYPOINTS[current][0]:<34} skipped")
            elif key in (13, 10):
                if _try_fit(clicks, (Ww, Hh)) is not None:
                    break
                print("  need at least 4 points (not all on one line) before finishing")
    finally:
        cv2.destroyWindow(win)

    court = _try_fit(clicks, (Ww, Hh))
    assert court is not None
    return court


# ---------------------------------------------------------------- lens model
# Normalised coordinates around the image centre with focal length = w/2. The exact
# focal length doesn't matter much: k1 absorbs it.

def _intrinsics(size: tuple[int, int]) -> np.ndarray:
    w, h = size
    return np.array([[w / 2, 0, w / 2], [0, w / 2, h / 2], [0, 0, 1]], dtype=np.float64)


def _undistort(pts: np.ndarray, size, k1: float) -> np.ndarray:
    if k1 == 0 or len(pts) == 0:
        return pts
    K = _intrinsics(size)
    dist = np.array([k1, 0, 0, 0], dtype=np.float64)
    return cv2.undistortPoints(pts.reshape(-1, 1, 2), K, dist, P=K).reshape(-1, 2)


def _distort(pts: np.ndarray, size, k1: float) -> np.ndarray:
    if k1 == 0 or len(pts) == 0:
        return pts
    K = _intrinsics(size)
    n = (pts - K[:2, 2]) / K[0, 0]
    r2 = (n ** 2).sum(axis=1, keepdims=True)
    return n * (1 + k1 * r2) * K[0, 0] + K[:2, 2]


def _homography(img: np.ndarray, crt: np.ndarray):
    H, _ = cv2.findHomography(img, crt, 0)
    return H


def _residual(img, crt, size, k1) -> float:
    und = _undistort(img, size, k1)
    H = _homography(und, crt)
    if H is None:
        return np.inf
    proj = cv2.perspectiveTransform(und.reshape(-1, 1, 2), H).reshape(-1, 2)
    return float(np.linalg.norm(proj - crt, axis=1).mean())


def _fit_k1(img, crt, size) -> float:
    coarse = np.linspace(-0.5, 0.2, 71)
    best = min(coarse, key=lambda k: _residual(img, crt, size, k))
    fine = np.linspace(best - 0.01, best + 0.01, 21)
    return float(min(fine, key=lambda k: _residual(img, crt, size, k)))
