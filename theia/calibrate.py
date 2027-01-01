"""Court calibration in the browser: show a frame of a set, fit the clicked court points, save.

One calibration per camera position; a camera that moves or is re-aimed during a set is not supported.
Access is the middleware's: a session, not a player account, and X-Theia on writes."""
from __future__ import annotations

import math
from pathlib import Path

import cv2
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, Response

from .court import KEYPOINTS, LINE_POINTS, Court
from .paths import Game

router = APIRouter()
MAX_ERROR_M = 0.4


def _set(sid: str) -> tuple[Game, str]:
    from .web import GAME_ID

    g = Game.open(GAME_ID)
    if sid not in g.sets():
        raise HTTPException(404, "no such video")
    return g, g.video_for(sid)


def _capture(video: str):
    c = cv2.VideoCapture(video)
    if not c.isOpened():
        raise HTTPException(404, "the video file cannot be read")
    return c


def _info(video: str) -> dict:
    c = _capture(video)
    fps = c.get(cv2.CAP_PROP_FPS) or 30.0
    out = {"width": int(c.get(cv2.CAP_PROP_FRAME_WIDTH)), "height": int(c.get(cv2.CAP_PROP_FRAME_HEIGHT)),
           "duration": max(0.0, c.get(cv2.CAP_PROP_FRAME_COUNT) / fps)}
    c.release()
    return out


def _result(court: Court) -> dict:
    return {"error_m": round(court.reprojection_error(), 3), "k1": round(court.k1, 3), "max_error_m": MAX_ERROR_M,
            "mirrored": court.mirrored(), "lines": [l.round(1).tolist() for l in court.lines_image()]}


@router.get("/static/calibrate.js")
def script():
    return FileResponse(Path(__file__).parent / "web_static" / "calibrate.js", media_type="text/javascript")


@router.get("/api/calib/{sid}")
def info(sid: str):
    g, video = _set(sid)
    from .who import court_name

    name = court_name(g.set_config(sid).get("court"))
    saved = None
    if name and g.calib(name).exists():
        court = Court.load(g.calib(name))
        lines = court.line_points if court.line_points is not None else []
        saved = {"name": name, **_result(court),
                 "points": [{"court": c.tolist(), "image": i.tolist()} for c, i in zip(court.court_points, court.image_points)]
                 + [{"court": [x, None], "image": [u, v]} for u, v, x in (l.tolist() for l in lines)]}
    return {**_info(video), "saved": saved,
            "keypoints": [{"label": label, "hint": hint, "court": list(xy)} for label, hint, xy in KEYPOINTS]
            + [{"label": label, "hint": hint, "court": [x, None]} for label, hint, x in LINE_POINTS]}


@router.get("/api/calib/{sid}/frame")
def frame(sid: str, t: float = 0.0):
    _, video = _set(sid)
    c = _capture(video)
    c.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t) * 1000 if math.isfinite(t) else 0.0)
    ok, img = c.read()
    c.release()
    if not ok:
        raise HTTPException(404, "no frame at that time")
    return Response(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes(), media_type="image/jpeg")


def _points(body: dict, width: int, height: int) -> tuple[list, list, list]:
    """(image points, court points, on-line points (u, v, court x)) from the clicks; only named ones,
    each once, inside the frame."""
    known = {xy for _, _, xy in KEYPOINTS} | {(x, None) for _, _, x in LINE_POINTS}
    try:
        pts = [((float(p["image"][0]), float(p["image"][1])),
                (float(p["court"][0]), None if p["court"][1] is None else float(p["court"][1])))
               for p in body["points"]]
    except (KeyError, TypeError, ValueError, IndexError):
        raise HTTPException(400, "points must be a list of {court: [x, y], image: [x, y]}")
    named = [c for _, c in pts]
    if len(set(named)) != len(named) or not set(named) <= known:
        raise HTTPException(400, "each court point once, and only the named ones")
    if not all(0 <= x <= width and 0 <= y <= height for (x, y), _ in pts):
        raise HTTPException(400, "a point lies outside the frame")
    full = [(i, c) for i, c in pts if c[1] is not None]
    # every corner-like point is on a sideline, so two on each is what makes the fit unique
    if min(sum(c[1] == side for _, c in full) for side in (0.0, 9.0)) < 2:
        raise HTTPException(400, "need at least 4 points, 2 or more on each sideline")
    return [i for i, _ in full], [c for _, c in full], [(*i, c[0]) for i, c in pts if c[1] is None]


@router.post("/api/calib/{sid}")
async def fit(sid: str, req: Request):
    """{points, save?}: the fitted lines and error; with save, store it as this video's calibration."""
    g, video = _set(sid)
    try:
        body = await req.json()  # the page's fetch sends no Content-Type, as for the other endpoints
    except ValueError:
        raise HTTPException(400, "not JSON")
    size = _info(video)
    img, crt, lines = _points(body, size["width"], size["height"])
    try:
        court = Court.from_points(img, crt, (size["width"], size["height"]), line_points=lines)
        out = _result(court)
    except (ValueError, cv2.error, ArithmeticError):  # LinAlgError is a ValueError
        raise HTTPException(400, "these points do not give a court; check the clicks")
    if body.get("save"):
        if out["mirrored"]:
            raise HTTPException(400, "the court is mirrored: sideline 1 and sideline 2 are swapped")
        if not out["error_m"] <= MAX_ERROR_M:
            raise HTTPException(400, f"fit error {out['error_m']:.2f} m is above {MAX_ERROR_M} m; redo the worst click")
        name = f"court_{sid}"  # prefixed: a video called "game" must not overwrite game.json
        court.save(g.calib(name))
        cfg = g.load()
        cfg["sets"][sid]["court"] = name
        g.save(cfg)
        out["name"] = name
    return out
