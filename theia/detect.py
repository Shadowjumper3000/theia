"""Stage 1: run the detector/tracker/OCR over the video and cache raw results.

This is the only expensive stage, so everything downstream reads these files:
detections.csv (tracked person boxes), balls.csv (ball candidates), ocr.csv (jersey
reads), appearance.npz (re-ID embeddings + shirt colours), meta.json.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .settings import Settings

COCO_PERSON = 0
COCO_SPORTS_BALL = 32


def load_model(weights: str, device: str, frame_hw: tuple[int, int], imgsz: int, task: str = "detect"):
    """Plain Ultralytics model, or an OpenVINO export of it for device 'intel:cpu' / 'intel:gpu'.

    OpenVINO models have a static input shape, so we export once per (weights, shape)
    with the input's aspect ratio (e.g. 736x1280 for 16:9) and cache the export next to
    the weights instead of letterboxing every frame to a square.
    Returns (model, imgsz to pass to predict).
    """
    from ultralytics import YOLO

    from .paths import model_path, models_root

    weights = model_path(weights)  # bare names are downloaded into / loaded from models/
    if not device.startswith("intel"):
        return YOLO(weights), imgsz
    h, w = frame_hw
    scale = imgsz / max(h, w)
    shape = [int(np.ceil(h * scale / 32) * 32), int(np.ceil(w * scale / 32) * 32)]
    # the "_openvino_model" suffix is how Ultralytics recognises the format
    ov_dir = models_root() / "openvino" / f"{Path(weights).stem}_{shape[0]}x{shape[1]}_openvino_model"
    if not ov_dir.exists():
        print(f"exporting {weights} to OpenVINO at {shape[0]}x{shape[1]} (one-time)...")
        exported = YOLO(weights).export(format="openvino", imgsz=shape, dynamic=False, verbose=False)
        ov_dir.parent.mkdir(parents=True, exist_ok=True)
        Path(exported).rename(ov_dir)
    return YOLO(str(ov_dir), task=task), shape


class PersonTracker:
    """ByteTrack from ultralytics over person boxes. `fps` is the rate update() is called at, `buffer_s` how long a
    lost player keeps their id, `match` the largest cost (1 - IoU x confidence) that still joins box and track."""

    def __init__(self, fps: float, activation: float, buffer_s: float = 2.0, match: float = 0.8):
        from types import SimpleNamespace

        from ultralytics.trackers.byte_tracker import BYTETracker

        self.tracker = BYTETracker(SimpleNamespace(
            track_high_thresh=activation, track_low_thresh=0.1, new_track_thresh=activation + 0.1,
            track_buffer=int(fps * buffer_s), match_thresh=match, fuse_score=True))

    def update(self, xyxy: np.ndarray, conf: np.ndarray) -> list[tuple[np.ndarray, int, float]]:
        """(detected box, track id, confidence) of every box that belongs to a track in this frame."""
        from ultralytics.engine.results import Boxes

        data = np.column_stack([xyxy, conf, np.zeros(len(conf))]).astype(np.float32).reshape(-1, 6)
        out = self.tracker.update(Boxes(data, (1, 1)))  # the image size is only needed for normalised boxes
        # columns x1 y1 x2 y2 id conf cls idx; idx points back at the detection (the box in `out` is the filtered one)
        return [(xyxy[int(r[7])], int(r[4]), float(r[5])) for r in out]


def far_band(court, W: int, H: int) -> tuple[int, int, int, int] | None:
    """Image rectangle covering the far half of the court plus the players standing in it.

    From a low camera behind an endline, far players are ~60 px tall; running the detector
    a second time on this band, upscaled, finds them (and the ball over there) far more
    reliably. The full frame is still processed; this only adds detections."""
    if court is None:
        return None

    def half(x_from: float, x_to: float) -> np.ndarray:
        xs, ys = np.meshgrid(np.linspace(x_from, x_to, 8), np.linspace(-1.5, 10.5, 8))
        img = court.to_image(np.stack([xs.ravel(), ys.ravel()], axis=1))
        return img[np.isfinite(img).all(axis=1)]

    def area(img: np.ndarray) -> float:
        return float(np.prod(img.max(axis=0) - img.min(axis=0))) if len(img) else np.inf

    # the far half is the one that looks smaller: works whichever endline the camera is behind
    img = min(half(9, 19.5), half(-1.5, 9), key=area)
    if len(img) == 0:
        return None
    x0, y0 = img.min(axis=0)
    x1, y1 = img.max(axis=0)
    x0, x1 = x0 - 0.05 * W, x1 + 0.05 * W
    y0, y1 = y0 - 0.15 * H, y1 + 0.03 * H  # room for bodies above the feet and for the ball
    x0, y0 = int(max(0, x0)), int(max(0, y0))
    x1, y1 = int(min(W, x1)), int(min(H, y1))
    if x1 - x0 < 64 or y1 - y0 < 32 or (x1 - x0) * (y1 - y0) > 0.6 * W * H:
        return None  # not a small far region (e.g. side-on camera): not worth a second pass
    return x0, y0, x1, y1


def detect_video(
    video: str | Path,
    out_dir: str | Path,
    settings: Settings,
    start: int = 0,
    end: int | None = None,
    ocr: bool = True,
    ball_weights: str | None = None,
    device: str = "cpu",
    court=None,
) -> None:
    """Detect + track players and ball, sample appearance, read jersey numbers.

    Dead time (between rallies, timeouts, side changes) is sampled only every
    `idle_stride` frames. As soon as a sampled frame shows a fast-moving ball, the
    frames skipped since the previous sample are processed too (so the serve isn't
    lost) and every frame is processed until the ball has been still/unseen for
    `idle_after_s`.
    """
    import supervision as sv

    from .appearance import AppearanceEncoder, torso_color
    from .jersey import JerseyReader

    s = settings
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    end = total if end is None else min(end, total)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)

    model, imgsz = load_model(s.weights, device, (H, W), s.imgsz)
    ball_model, ball_imgsz = load_model(ball_weights, device, (H, W), s.imgsz) if ball_weights else (None, None)
    ball_classes = ({i for i, n in ball_model.names.items() if "ball" in n.lower()}
                    if ball_model is not None else {COCO_SPORTS_BALL})
    classes = [COCO_PERSON] if ball_model else [COCO_PERSON, COCO_SPORTS_BALL]
    band = far_band(court, W, H) if s.far_band else None
    if band:
        bx0, by0, bx1, by1 = band
        band_sz = int(min(1920, np.ceil(max(bx1 - bx0, by1 - by0) * s.far_band_scale / 32) * 32))
        band_model, band_imgsz = load_model(s.weights, device, (by1 - by0, bx1 - bx0), band_sz)
        print(f"far-court band {band} upscaled to {band_imgsz}")
    tracker = PersonTracker(fps, s.person_conf)
    reader = JerseyReader(s.ocr_backend) if ocr else None
    encoder = AppearanceEncoder()

    people, balls, reads = [], [], []
    app_rows: list[tuple[int, int]] = []
    app_emb: list[np.ndarray] = []
    app_col: list[np.ndarray] = []
    last_ocr: dict[int, int] = {}
    last_reid: dict[int, int] = {}
    ocr_every = max(1, int(s.ocr_every_s * fps))
    stride = max(1, s.idle_stride)
    fast = s.ball_motion_frac * H  # px per frame that counts as "ball in play"
    idle_after = int(s.idle_after_s * fps)
    conf_floor = min(s.person_conf, s.ball_conf)

    def detect(frame, with_band: bool):
        res = model.predict(frame, imgsz=imgsz, conf=conf_floor, classes=classes, device=device, verbose=False)[0]
        det = sv.Detections.from_ultralytics(res)
        if band and with_band:
            crop = frame[by0:by1, bx0:bx1]
            r2 = band_model.predict(crop, imgsz=band_imgsz, conf=conf_floor, classes=classes, device=device, verbose=False)[0]
            d2 = sv.Detections.from_ultralytics(r2)
            if len(d2):
                d2.xyxy = d2.xyxy + np.array([bx0, by0, bx0, by0], dtype=d2.xyxy.dtype)
                det = sv.Detections.merge([det, d2]).with_nms(threshold=0.5, class_agnostic=False)
        if ball_model is not None:
            rb = ball_model.predict(frame, imgsz=ball_imgsz, conf=s.ball_conf, device=device, verbose=False)[0]
            bd = sv.Detections.from_ultralytics(rb)
        else:
            bd = det
        keep = np.isin(bd.class_id, list(ball_classes)) & (bd.confidence >= s.ball_conf)
        cands = []
        for (x1, y1, x2, y2), c in zip(bd.xyxy[keep], bd.confidence[keep]):
            cands.append(((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1, float(c)))
        cands.sort(key=lambda r: -r[4])
        return det, cands[:3]  # a few candidates; the ball tracker picks the consistent one

    def record(f, frame, det, cands):
        persons = det[(det.class_id == COCO_PERSON) & (det.confidence >= s.person_conf)]
        rows = tracker.update(persons.xyxy, persons.confidence)
        for box, tid, c in rows:
            people.append((f, int(tid), *map(float, box), float(c)))
        # appearance samples for offline identity linking
        due = [(int(t), b) for b, t, _ in rows
               if b[3] - b[1] >= s.reid_min_box_h and f - last_reid.get(int(t), -10**9) >= s.reid_every]
        if due:
            embs = encoder.embed(frame, np.stack([b for _, b in due]))
            for (tid, box), e in zip(due, embs):
                last_reid[tid] = f
                app_rows.append((f, tid))
                app_emb.append(e)
                app_col.append(torso_color(frame, box))
        if reader:
            # read the few big-enough players whose number we checked least recently
            due = [(last_ocr.get(int(t), -10**9), int(t), b) for b, t, _ in rows
                   if b[3] - b[1] >= s.ocr_min_box_h and f - last_ocr.get(int(t), -10**9) >= ocr_every]
            for _, tid, box in sorted(due, key=lambda d: d[0])[:s.ocr_max_per_frame]:
                last_ocr[tid] = f
                reads.extend((f, tid, num, oc) for num, oc in reader.read(frame, box))
        balls.extend((f, *b) for b in cands)

    def best_ball(cands):
        good = [b for b in cands if b[4] >= s.ball_acquire_conf]
        return np.array(good[0][:2]) if good else None

    skipped: list[tuple[int, np.ndarray]] = []  # frames not yet processed since the last sample
    active_until = start - 1
    prev_ball, prev_f = None, None
    n_processed = 0
    t0 = time.time()
    for f in range(start, end):
        ok, frame = cap.read()
        if not ok:
            end = f
            break
        active = f <= active_until
        if not active and (f - start) % stride:
            skipped.append((f, frame))
            continue

        det, cands = detect(frame, with_band=active)
        ball = best_ball(cands)
        moving = (ball is not None and prev_ball is not None and f != prev_f
                  and np.linalg.norm(ball - prev_ball) / (f - prev_f) >= fast)
        if ball is not None:
            prev_ball, prev_f = ball, f
        if moving:
            if not active:  # play (re)started between samples: catch up on the frames we skipped
                for sf, sframe in skipped:
                    record(sf, sframe, *detect(sframe, with_band=True))
                    n_processed += 1
                det, cands = detect(frame, with_band=True)
            active_until = f + idle_after
        skipped.clear()
        record(f, frame, det, cands)
        n_processed += 1

        done = f - start + 1
        if done % 100 < (stride if not active else 1):
            el = time.time() - t0
            rate = done / el
            print(f"  frame {f}/{end}  {rate:.1f} video-fps ({n_processed / el:.1f} model-fps, "
                  f"{'play' if f <= active_until else 'idle'})  eta {(end - f) / rate / 60:.1f} min", flush=True)
    cap.release()

    pd.DataFrame(people, columns=["frame", "track_id", "x1", "y1", "x2", "y2", "conf"]).to_csv(out_dir / "detections.csv", index=False)
    pd.DataFrame(balls, columns=["frame", "x", "y", "w", "h", "conf"]).to_csv(out_dir / "balls.csv", index=False)
    pd.DataFrame(reads, columns=["frame", "track_id", "number", "conf"]).to_csv(out_dir / "ocr.csv", index=False)
    ar = np.array(app_rows, dtype=np.int32).reshape(-1, 2)
    np.savez_compressed(out_dir / "appearance.npz", frame=ar[:, 0], track_id=ar[:, 1],
                        emb=np.array(app_emb, dtype=np.float16).reshape(len(app_emb), -1),
                        color=np.array(app_col, dtype=np.float32).reshape(-1, 3))
    meta = {"video": str(Path(video).resolve()), "fps": fps, "width": W, "height": H, "start": start, "end": end,
            "idle_stride": stride, "processed_frames": n_processed, "far_band": band}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"processed {n_processed}/{end - start} frames in {(time.time() - t0) / 60:.1f} min: "
          f"{len(people)} person boxes, {len(balls)} ball candidates, {len(reads)} jersey reads, "
          f"{len(app_rows)} appearance samples")
