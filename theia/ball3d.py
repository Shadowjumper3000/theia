"""Recover 3-D ball trajectories between touches from a single calibrated camera.

A single camera can't triangulate a point from one frame, but between two touches
the ball follows a known parabola (projectile motion under gravity). Fitting that
parabola to the image track over several frames pins down the 3-D flight, using the
court homography to build an approximate camera (focal length estimated via Zhang's
two-image-of-the-absolute-conic constraints, since the court plane gives one image).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from theia.court import Court, _distort, _undistort
from theia.settings import Settings

G = np.array([0.0, 0.0, -9.81])  # gravity, court frame (z up)


@dataclass
class Camera:
    """Pinhole camera with one radial coefficient, consistent with Court's lens model."""
    K: np.ndarray  # 3x3, principal point centred, square pixels
    Rt: np.ndarray  # 3x4 [r1 r2 r3 t], world (court metres) -> camera
    k1: float
    image_size: tuple[int, int]  # (w, h)

    def project(self, X) -> np.ndarray:
        """Nx3 court metres -> Nx2 distorted image px."""
        Xw = np.asarray(X, dtype=np.float64).reshape(-1, 3)
        R, t = self.Rt[:, :3], self.Rt[:, 3]
        Xc = Xw @ R.T + t
        uvw = Xc @ self.K.T
        uv = uvw[:, :2] / uvw[:, 2:3]
        return _distort(uv, self.image_size, self.k1)

    def center(self) -> np.ndarray:
        """Camera centre in court metres (z > 0 by construction, see camera_from_court)."""
        R, t = self.Rt[:, :3], self.Rt[:, 3]
        return -R.T @ t


def camera_from_court(court: Court, focal_px: float | None = None) -> Camera:
    """Build an approximate camera from the court homography.

    K^-1 H_inv = lambda [r1 r2 t]. The focal length is the only unknown intrinsic
    (principal point is assumed centred, pixels square); shifting the principal
    point to the origin turns K into diag(f, f, 1), which lets Zhang's two
    constraints on the rotation columns (orthogonality, equal norm) be solved for f.
    """
    w, h = court.image_size
    cx, cy = w / 2.0, h / 2.0
    Hinv = court.H_inv

    if focal_px is None:
        T = np.array([[1.0, 0.0, -cx], [0.0, 1.0, -cy], [0.0, 0.0, 1.0]])
        Hp = T @ Hinv
        h1, h2 = Hp[:, 0], Hp[:, 1]
        scale2 = float(np.abs(Hp).max()) ** 2
        eps = 1e-9 * max(scale2, 1e-12)
        candidates = []
        denom_a = h1[2] * h2[2]
        if abs(denom_a) > eps:
            f2 = -(h1[0] * h2[0] + h1[1] * h2[1]) / denom_a
            if np.isfinite(f2) and f2 > 0:
                candidates.append(np.sqrt(f2))
        denom_b = h2[2] ** 2 - h1[2] ** 2
        if abs(denom_b) > eps:
            f2 = (h1[0] ** 2 + h1[1] ** 2 - h2[0] ** 2 - h2[1] ** 2) / denom_b
            if np.isfinite(f2) and f2 > 0:
                candidates.append(np.sqrt(f2))
        focal_px = float(np.mean(candidates)) if candidates else 0.8 * w

    K = np.array([[focal_px, 0.0, cx], [0.0, focal_px, cy], [0.0, 0.0, 1.0]])
    M = np.linalg.inv(K) @ Hinv  # = lambda [r1 r2 t]
    c1, c2, c3 = M[:, 0], M[:, 1], M[:, 2]
    lam = (np.linalg.norm(c1) + np.linalg.norm(c2)) / 2.0
    r1, r2, t = c1 / lam, c2 / lam, c3 / lam
    r3 = np.cross(r1, r2)
    if np.dot(r3, t) > 0:  # centre z = -(r3 . t); flip so it comes out positive
        r3 = -r3
    R = np.stack([r1, r2, r3], axis=1)
    Rt = np.concatenate([R, t.reshape(3, 1)], axis=1)
    return Camera(K=K, Rt=Rt, k1=court.k1, image_size=court.image_size)


@dataclass
class Flight:
    """A projectile arc: p(t) = p0 + v0*t + 0.5*g*t^2, t = (frame - frame0) / fps."""
    frame0: int
    p0: np.ndarray
    v0: np.ndarray
    rms_px: float
    frames: np.ndarray

    def positions(self, frames, fps: float) -> np.ndarray:
        t = (np.asarray(frames, dtype=np.float64) - self.frame0) / fps
        return self.p0[None, :] + self.v0[None, :] * t[:, None] + 0.5 * G[None, :] * (t[:, None] ** 2)


_HINT_PX_PER_M = 3.0  # prior weight: 1 m of hint error costs about this many px of residual


def _backproject_to_z(cam: Camera, uv_pt: np.ndarray, z: float) -> np.ndarray:
    """Ray from the camera centre through an image point, intersected with plane Z=z."""
    und = _undistort(uv_pt.reshape(1, 2), cam.image_size, cam.k1)[0]
    ray_cam = np.linalg.solve(cam.K, np.array([und[0], und[1], 1.0]))
    R = cam.Rt[:, :3]
    ray_world = R.T @ ray_cam
    C = cam.center()
    if abs(ray_world[2]) < 1e-9:
        return np.array([C[0], C[1], z])
    s = (z - C[2]) / ray_world[2]
    s = max(s, 1.0)  # keep the initial guess meaningfully in front of the camera (avoids zero-depth degeneracy)
    return C + s * ray_world


def fit_flight(cam: Camera, frames: np.ndarray, uv: np.ndarray, fps: float,
               start_hint=None, end_hint=None, hint_sigma_m: float = 1.0) -> Flight | None:
    """Nonlinear least squares fit of a projectile arc to observed image points."""
    frames = np.asarray(frames, dtype=np.float64)
    uv = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
    if len(frames) < 4 or len(uv) != len(frames):
        return None
    frame0 = frames[0]
    t = (frames - frame0) / fps
    T = float(t[-1] - t[0])
    if T <= 0:
        return None

    if start_hint is not None and end_hint is not None:
        p_start = np.asarray(start_hint, dtype=np.float64)
        p_end = np.asarray(end_hint, dtype=np.float64)
    else:
        p_start = _backproject_to_z(cam, uv[0], 2.0)
        p_end = _backproject_to_z(cam, uv[-1], 2.0)

    v0_init = np.empty(3)
    v0_init[:2] = (p_end[:2] - p_start[:2]) / T
    v0_init[2] = (p_end[2] - p_start[2]) / T + 0.5 * 9.81 * T
    x0 = np.concatenate([p_start, v0_init])

    def residuals(x: np.ndarray) -> np.ndarray:
        p0, v0 = x[:3], x[3:]
        pos = p0[None, :] + v0[None, :] * t[:, None] + 0.5 * G[None, :] * (t[:, None] ** 2)
        r = (cam.project(pos) - uv).ravel()
        extra = []
        if start_hint is not None:
            extra.append(_HINT_PX_PER_M * (p0 - np.asarray(start_hint, dtype=np.float64)) / hint_sigma_m)
        if end_hint is not None:
            pos_end = p0 + v0 * t[-1] + 0.5 * G * t[-1] ** 2
            extra.append(_HINT_PX_PER_M * (pos_end - np.asarray(end_hint, dtype=np.float64)) / hint_sigma_m)
        return np.concatenate([r, *extra]) if extra else r

    try:
        res = least_squares(residuals, x0, loss="soft_l1", f_scale=3.0)
    except Exception:
        return None
    if not res.success:
        return None

    p0, v0 = res.x[:3], res.x[3:]
    pos = p0[None, :] + v0[None, :] * t[:, None] + 0.5 * G[None, :] * (t[:, None] ** 2)
    rms_px = float(np.sqrt(np.mean(np.sum((cam.project(pos) - uv) ** 2, axis=1))))
    return Flight(frame0=int(frame0), p0=p0, v0=v0, rms_px=rms_px, frames=frames.astype(int))


def reconstruct(ball_uv: np.ndarray, start_frame: int,
                 anchors: list[tuple[int, tuple[float, float, float] | None, float]],
                 cam: Camera, fps: float, s: Settings) -> np.ndarray:
    """Fit a flight between each pair of consecutive anchors, fill in court xyz where accepted."""
    ball_uv = np.asarray(ball_uv, dtype=np.float64).reshape(-1, 2)
    n = len(ball_uv)
    out = np.full((n, 3), np.nan)
    frame_idx = start_frame + np.arange(n)
    anchors = sorted(anchors, key=lambda a: a[0])

    for (f0, hint0, sigma0), (f1, hint1, sigma1) in zip(anchors, anchors[1:]):
        lo, hi = f0 + 2, f1 - 2  # drop 2 frames next to each anchor: contact motion blur/occlusion
        in_span = (frame_idx >= lo) & (frame_idx <= hi)
        has_ball = ~np.isnan(ball_uv[:, 0]) & ~np.isnan(ball_uv[:, 1])
        valid = in_span & has_ball
        if valid.sum() < s.flight_min_points:
            continue

        sigmas = [sg for hint, sg in ((hint0, sigma0), (hint1, sigma1)) if hint is not None]
        hint_sigma = float(np.mean(sigmas)) if sigmas else 1.0

        flight = fit_flight(cam, frame_idx[valid], ball_uv[valid], fps,
                             start_hint=hint0, end_hint=hint1, hint_sigma_m=hint_sigma)
        if flight is None or flight.rms_px > s.flight_max_rms_px:
            continue

        full_frames = np.arange(f0, f1 + 1)
        pos = flight.positions(full_frames, fps)
        speed = np.linalg.norm(flight.v0[None, :] + G[None, :] * ((full_frames - flight.frame0) / fps)[:, None], axis=1)
        if np.any(pos[:, 2] < -0.3) or np.any(speed > 40.0):
            continue

        rows = full_frames - start_frame
        keep = (rows >= 0) & (rows < n)
        out[rows[keep]] = pos[keep]

    return out
