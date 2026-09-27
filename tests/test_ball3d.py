import numpy as np

from theia.ball3d import Camera, camera_from_court, fit_flight, reconstruct
from theia.court import Court, _distort
from theia.settings import Settings

IMG_SIZE = (1920, 1080)
TRUE_F = 1100.0


def _true_camera(k1: float = 0.0) -> Camera:
    """Camera 5 m behind the x=0 endline at y=4.5, height 2.0 m, looking along +x, pitched down ~8deg."""
    K = np.array([[TRUE_F, 0, IMG_SIZE[0] / 2], [0, TRUE_F, IMG_SIZE[1] / 2], [0, 0, 1]])
    C = np.array([-5.0, 4.5, 2.0])
    pitch = np.radians(8.0)  # tilt down from horizontal
    # camera looks along +x world; camera axes: forward=+x(world) tilted down, right=+y(world)... build via basis
    forward = np.array([np.cos(pitch), 0.0, -np.sin(pitch)])
    right = np.array([0.0, 1.0, 0.0])
    down = np.cross(forward, right)
    down /= np.linalg.norm(down)
    right = np.cross(down, forward)
    # camera frame axes expressed in world coords: x_cam=right, y_cam=down, z_cam=forward
    R = np.stack([right, down, forward], axis=0)  # rows = camera axes in world -> world->camera rotation
    t = -R @ C
    Rt = np.concatenate([R, t.reshape(3, 1)], axis=1)
    return Camera(K=K, Rt=Rt, k1=k1, image_size=IMG_SIZE)


def _court_points():
    pts = [(0, 0, 0), (0, 9, 0), (18, 9, 0), (18, 0, 0), (9, 0, 0), (9, 9, 0),
           (6, 0, 0), (6, 9, 0), (12, 0, 0), (12, 9, 0), (3, 3, 0), (15, 6, 0)]
    return np.array(pts, dtype=float)


def test_camera_from_court_no_distortion():
    true_cam = _true_camera(k1=0.0)
    crt = _court_points()
    img = true_cam.project(crt)
    court = Court.from_points(img, crt[:, :2], IMG_SIZE, k1=0.0)

    cam = camera_from_court(court)
    assert abs(cam.K[0, 0] - TRUE_F) / TRUE_F < 0.05
    assert np.linalg.norm(cam.center() - true_cam.center()) < 0.3

    ground = np.array([[5, 2, 0], [10, 7, 0], [1, 8, 0]])
    got = cam.project(ground)
    want = court.to_image(ground[:, :2])
    assert np.allclose(got, want, atol=1.0)

    net_top = np.array([[9.0, 4.5, 2.43]])
    got_net = cam.project(net_top)[0]
    want_net = true_cam.project(net_top)[0]
    assert np.linalg.norm(got_net - want_net) < 3.0


def test_camera_from_court_with_distortion():
    true_cam = _true_camera(k1=-0.1)
    crt = _court_points()
    img = true_cam.project(crt)  # project() already applies k1=-0.1 distortion
    court = Court.from_points(img, crt[:, :2], IMG_SIZE, k1=-0.1)

    cam = camera_from_court(court)
    assert abs(cam.K[0, 0] - TRUE_F) / TRUE_F < 0.07


def _serve_flight_truth():
    p0 = np.array([-1.0, 2.0, 2.8])
    p1 = np.array([14.0, 6.0, 0.0])
    T = 1.1
    v0 = np.empty(3)
    v0[:2] = (p1[:2] - p0[:2]) / T
    v0[2] = (p1[2] - p0[2]) / T + 0.5 * 9.81 * T
    return p0, v0, T


def test_fit_flight_recovers_trajectory():
    rng = np.random.default_rng(0)
    cam = _true_camera(k1=0.0)
    p0, v0, T = _serve_flight_truth()
    p1 = np.array([14.0, 6.0, 0.0])
    fps = 30.0
    n = int(round(T * fps)) + 1
    frames_all = np.arange(n)
    t = frames_all / fps
    pos_true = p0[None, :] + v0[None, :] * t[:, None] + 0.5 * np.array([0, 0, -9.81])[None, :] * (t[:, None] ** 2)
    uv_true = cam.project(pos_true)
    uv_noisy = uv_true + rng.normal(scale=1.0, size=uv_true.shape)

    keep = rng.random(n) > 0.2
    keep[0] = keep[-1] = True  # keep endpoints so the fitted window spans the full flight
    frames = frames_all[keep]
    uv = uv_noisy[keep]

    flight = fit_flight(cam, frames, uv, fps)
    assert flight is not None
    pos_fit = flight.positions(frames_all, fps)
    rms = np.sqrt(np.mean(np.sum((pos_fit - pos_true) ** 2, axis=1)))
    assert rms < 0.35

    flight_hinted = fit_flight(cam, frames, uv, fps, start_hint=tuple(p0), end_hint=tuple(p1), hint_sigma_m=1.0)
    assert flight_hinted is not None
    pos_hinted = flight_hinted.positions(frames_all, fps)
    rms_hinted = np.sqrt(np.mean(np.sum((pos_hinted - pos_true) ** 2, axis=1)))
    assert rms_hinted < 0.25


def test_reconstruct_between_anchors_and_rejects_garbage():
    rng = np.random.default_rng(1)
    cam = _true_camera(k1=0.0)
    p0, v0, T = _serve_flight_truth()
    fps = 30.0
    n = int(round(T * fps)) + 1
    frames_all = np.arange(n)
    t = frames_all / fps
    pos_true = p0[None, :] + v0[None, :] * t[:, None] + 0.5 * np.array([0, 0, -9.81])[None, :] * (t[:, None] ** 2)
    uv_true = cam.project(pos_true)
    uv = uv_true + rng.normal(scale=0.5, size=uv_true.shape)

    s = Settings()
    anchors = [(0, (float(p0[0]), float(p0[1]), s.contact_height_m), 1.0),
               (n - 1, (14.0, 6.0, 0.0), 0.2)]

    out = reconstruct(uv, 0, anchors, cam, fps, s)
    covered = np.arange(2, n - 2)  # anchors exclude 2 frames on each side
    assert not np.any(np.isnan(out[covered]))
    err = np.linalg.norm(out[covered] - pos_true[covered], axis=1)
    assert np.sqrt(np.mean(err ** 2)) < 0.4

    garbage_uv = rng.uniform(low=[0, 0], high=IMG_SIZE, size=(n, 2))
    out_garbage = reconstruct(garbage_uv, 0, anchors, cam, fps, s)
    assert np.all(np.isnan(out_garbage))
