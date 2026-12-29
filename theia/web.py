"""Web UI for theia: add videos (upload or link), run the ball-only analysis, label touches to
train the action model, read the data sheets and watch the video synced to them.

    theia web --port 8000

All videos live in one game (default `web`) as separate sets, so labels from training footage
train the model used on game footage. Heavy work runs as `python -m theia.cli ...` subprocesses
(jobs); the page polls /api/jobs. No authentication: bind to a trusted network only.
"""
from __future__ import annotations

import io
import json
import re
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response

from . import auth, fixes, share, sheet, players
from .paths import Game, home
from .players import roster_of

GAME_ID = "web"
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".mkv", ".avi", ".webm"}
ROLES = ("training", "game")
LABEL_SPREAD_S = 0.8  # shortcut: one constant for every touch type; lower it if fast block/dig pairs get merged
LABELS = ["serve", "reception", "set", "attack", "block", "dig", "free-ball", "no-touch"]

app = FastAPI(title="theia", docs_url=None, redoc_url=None, openapi_url=None)
app.middleware("http")(auth.middleware)
for _r in (auth.router, sheet.router, players.router, share.router):
    app.include_router(_r)
JOBS: dict[str, dict] = {}
_lock = threading.Lock()


# ------------------------------------------------------------------ storage

def uploads() -> Path:
    p = home() / "data" / "uploads"
    p.mkdir(parents=True, exist_ok=True)
    return p


def proxies() -> Path:
    p = home() / "data" / "proxy"
    p.mkdir(parents=True, exist_ok=True)
    return p


def game() -> Game:
    try:
        return Game.open(GAME_ID)
    except FileNotFoundError:
        stub = uploads() / ".stub.mp4"
        stub.touch()
        g = Game.create(GAME_ID, stub, "A (near)", "B (far)")
        return g


def slug(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).stem).strip("._-") or "video"
    return s[:60]


def probe(path: Path) -> dict:
    import cv2

    c = cv2.VideoCapture(str(path))
    fps = c.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(c.get(cv2.CAP_PROP_FRAME_COUNT))
    out = {"fps": fps, "frames": n, "duration": n / fps, "width": int(c.get(3)), "height": int(c.get(4))}
    c.release()
    return out


def register(path: Path, role: str) -> str:
    """Add a video as a set (idempotent); returns the set id."""
    g = game()
    sid = slug(path.name)
    cfg = g.load()
    if sid in cfg["sets"] and cfg["sets"][sid].get("video") == str(path.resolve()):
        return sid
    g.add_set(sid, None, 0, None, video=path)
    cfg = g.load()
    cfg["sets"][sid].update({"role": role, "name": path.name})
    g.save(cfg)
    return sid


def scan():
    for role in ROLES:
        d = uploads() / role
        if d.is_dir():
            for f in sorted(d.iterdir()):
                if f.suffix.lower() in VIDEO_EXT and f.stat().st_size > 0 and not _downloading(f):
                    register(f, role)


def _downloading(f: Path) -> bool:
    if time.time() - f.stat().st_mtime < 30:  # still being written (by a job or by hand)
        return True
    return any(j["state"] == "running" and j.get("file") == str(f) for j in JOBS.values())


# ------------------------------------------------------------------ jobs

def new_job(kind: str, title: str, set_id: str | None = None, **extra) -> dict:
    jid = f"{int(time.time() * 1000)}"
    log = home() / "work" / GAME_ID / f"job_{jid}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    j = {"id": jid, "kind": kind, "title": title, "set": set_id, "state": "running", "log": str(log),
         "started": time.time(), "ended": None, "step": "", **extra}
    with _lock:
        JOBS[jid] = j
    return j


def finish(j: dict, ok: bool):
    j["state"] = "done" if ok else "failed"
    j["ended"] = time.time()


def sh(j: dict, argv: list[str], step: str) -> bool:
    j["step"] = step
    with open(j["log"], "a") as f:
        f.write(f"\n$ {' '.join(argv)}\n")
        f.flush()
        p = subprocess.Popen(argv, stdout=f, stderr=subprocess.STDOUT, cwd=str(home()), env=_env())
        j["pid"] = p.pid
        return p.wait() == 0


def _env() -> dict:
    """Subprocesses (whistle detection) expect `ffmpeg` on PATH: expose the bundled binary."""
    import os

    d = home() / "models" / "bin"
    d.mkdir(parents=True, exist_ok=True)
    link = d / "ffmpeg"
    if not link.exists():
        link.symlink_to(ffmpeg())
    return {**os.environ, "PATH": f"{d}{os.pathsep}{os.environ.get('PATH', '')}"}


def cli(*args: str) -> list[str]:
    return [sys.executable, "-m", "theia.cli", *args]


def ffmpeg() -> str:
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def make_proxy(j: dict, sid: str) -> Path | None:
    src = Path(game().video_for(sid))
    dst = proxies() / f"{sid}.mp4"
    if dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime:
        return dst
    tmp = dst.with_suffix(".part.mp4")
    ok = sh(j, [ffmpeg(), "-y", "-hide_banner", "-loglevel", "error", "-i", str(src), "-vf", "scale=960:-2",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "28", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "96k",
                "-movflags", "+faststart", str(tmp)], "web preview")
    if ok:
        tmp.replace(dst)
        return dst
    return None


def video_date(path: str) -> str:
    """Recording day: the file's creation_time tag, else its modification day."""
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format_tags=creation_time", "-of", "csv=p=0",
                              str(path)], capture_output=True, text=True, timeout=30).stdout.strip()
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}.*", out):
            return out[:10]
    except (OSError, subprocess.SubprocessError):
        pass
    return time.strftime("%Y-%m-%d", time.localtime(Path(path).stat().st_mtime))


def match_name(mid: str) -> str:
    m = game().load().get("matches", {}).get(mid, {})
    return f"{m['title']} - {m['date']}" if m.get("title") and m.get("date") else m.get("title", mid)


def match_of(sid: str) -> str:
    return game().set_config(sid).get("match") or sid


def match_complete(sid: str) -> bool:
    """Every set of this set's match has its analysis output (a reel across a half-analysed match
    would be rebuilt after each set)."""
    g = game()
    out = home() / "output" / GAME_ID
    m = match_of(sid)
    return all((out / f"{x}_ball_rallies.csv").exists() for x in g.sets() if match_of(x) == m)


def donor_games() -> list[str]:
    """Other games in this install that have labelled touches (hand or contact-sheet labels):
    their labels train the model while this game has none of its own."""
    w = home() / "work"
    return sorted({d.parent.parent.parent.name for d in w.glob("*/*/labelsheets/ai_labels*.csv") if d.parent.parent.parent.name != GAME_ID}
                  | {d.parent.name for d in (home() / "input").glob("*/*_touch_labels.csv") if d.parent.name != GAME_ID})


def run_pipeline(j: dict, sid: str, start_s: float | None, end_s: float | None, render: bool):
    try:
        g = game()
        cfg = g.load()
        info = probe(Path(g.video_for(sid)))
        fps = info["fps"]
        s = cfg["sets"][sid]
        s["start"] = int((start_s or 0) * fps)
        s["end"] = int(end_s * fps) if end_s else None
        g.save(cfg)
        ok = make_proxy(j, sid) is not None
        ok = ok and sh(j, cli("candidates", GAME_ID, sid), "ball pass + touch candidates")
        has_labels = any(set_state(s)["labels"] for s in g.sets()) or any(
            (home() / "work" / GAME_ID).glob("*/labelsheets/ai_labels*.csv"))
        donors = donor_games()
        if ok and (has_labels or donors):
            argv = cli("actions", GAME_ID, sid) + (["--render"] if render else []) + (["--train-on", *donors] if donors else [])
            ok = sh(j, argv, "classify touches, rallies, score")
            if ok and match_complete(sid):  # bonus: a missing hype song must not fail the analysis
                sh(j, cli("reel", GAME_ID, sid), "hype reel")
                sh(j, cli("clips", GAME_ID, sid), "hype clips")
        elif ok:
            with open(j["log"], "a") as f:
                f.write("\nNo labelled touches yet: only candidates were produced. Label some on the Label tab, "
                        "then run again.\n")
        finish(j, ok)
    except Exception as e:
        with open(j["log"], "a") as f:
            f.write(f"\nERROR {e!r}\n")
        finish(j, False)


def google_photos_items(url: str) -> list[str]:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    html = urllib.request.urlopen(req, timeout=60).read().decode("utf8", "replace")
    seen: dict[str, None] = {}
    for m in re.finditer(r'\["(https://lh3\.googleusercontent\.com/pw/[^"]+)",\d+,\d+,null,null,null,null,null,'
                         r'\[[^\]]*\],\[\d+\]', html):
        seen[m.group(1)] = None
    return list(seen)


def log_download(**row):
    """One JSON line per downloaded file (url, item, bytes): work/<game>/downloads.jsonl."""
    f = home() / "work" / GAME_ID / "downloads.jsonl"
    f.parent.mkdir(parents=True, exist_ok=True)
    with open(f, "a") as fh:
        fh.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), **row}) + "\n")


def download(j: dict, url: str, role: str):
    try:
        if "photos.app.goo.gl" in url or "photos.google.com/share" in url:
            items = [u + "=dv" for u in google_photos_items(url)]
            if not items:
                raise RuntimeError("no items found in that album link")
        else:
            items = [url]
        d = uploads() / role
        d.mkdir(exist_ok=True)
        base = slug(Path(url.split("?")[0]).name) if len(items) == 1 and "=dv" not in items[0] else role
        for i, u in enumerate(items, 1):
            name = f"{base}_{i}.mp4" if len(items) > 1 else f"{base}.mp4"
            dst = d / name
            j["file"] = str(dst)
            j["step"] = f"downloading {name} ({i}/{len(items)})"
            req = urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=120) as r, open(str(dst) + ".part", "wb") as f:
                ctype = r.headers.get("content-type", "")
                if not ctype.startswith("video") and "octet" not in ctype:
                    Path(str(dst) + ".part").unlink(missing_ok=True)
                    continue
                total = int(r.headers.get("content-length") or 0)
                got = 0
                while chunk := r.read(1 << 20):
                    f.write(chunk)
                    got += len(chunk)
                    j["progress"] = got / total if total else None
            if total and got != total:  # a dropped connection must not leave a short file that looks complete
                raise RuntimeError(f"{name}: got {got} of {total} bytes")
            Path(str(dst) + ".part").replace(dst)
            sid = register(dst, role)
            src = {"url": url, "item": i, "of": len(items), "bytes": got, "expected_bytes": total or None}
            log_download(file=name, set=sid, **src)
            cfg = game().load()
            cfg["sets"][sid]["source"] = src
            game().save(cfg)
        finish(j, True)
    except Exception as e:
        with open(j["log"], "a") as f:
            f.write(f"ERROR {e!r}\n")
        finish(j, False)


# ------------------------------------------------------------------ results

def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    df = pd.read_csv(path)
    return json.loads(df.to_json(orient="records"))


def team_names(sid: str) -> dict:
    """{"A": ours (near), "B": theirs} from a match title like "DUWO07 vs WSV"."""
    g = game()
    t = g.load().get("matches", {}).get(match_of(sid), {}).get("title", "")
    parts = re.split(r"\s+vs\.?\s+", t, maxsplit=1, flags=re.I)
    return {"A": parts[0], "B": parts[1]} if len(parts) == 2 else {"A": "Team A", "B": "Team B"}


def set_label(sid: str) -> str:
    """What the UI calls a video: the match title (or Training / Video) and its part number, never the file name."""
    g = game()
    role = g.set_config(sid).get("role", "game")
    name = lambda x: (match_name(match_of(x)) if g.set_config(x).get("match") else None) or (
        "Training" if g.set_config(x).get("role") == "training" else "Video")
    key = name(sid)
    same = sorted(x for x in g.sets() if name(x) == key)
    kind = "set" if g.set_config(sid).get("match") else "match"  # a video of a match is one set of it
    return key if len(same) == 1 else f"{key} - {kind} {same.index(sid) + 1}"


def set_state(sid: str) -> dict:
    g = game()
    cfg = g.set_config(sid)
    sp = g.set(sid)
    labels = g.root / f"{sid}_touch_labels.csv"
    n_lab = 0
    if labels.exists():
        n_lab = int(pd.read_csv(labels).label.isin(LABELS).sum())
    cands = sp.work / "candidates.csv"
    out = home() / "output" / GAME_ID
    s = {"id": sid, "name": cfg.get("name", sid), "role": cfg.get("role", "game"),
         "candidates": len(pd.read_csv(cands)) if cands.exists() else 0,
         "labels": n_lab,
         "analysed": (out / f"{sid}_ball_rallies.csv").exists(),
         "proxy": (proxies() / f"{sid}.mp4").exists(),
         "rendered": (out / f"{sid}_ball_actions.mp4").exists(),
         "match": cfg.get("match") or sid,
         "label": set_label(sid), "teams": team_names(sid),
         "match_title": g.load().get("matches", {}).get(cfg.get("match") or sid, {}).get("title", ""),
         "match_name": match_name(cfg["match"]) if cfg.get("match") else "",
         "reel": (out / f"{cfg.get('match') or sid}_reel.mp4").exists()}
    try:
        s["size_mb"] = round(Path(g.video_for(sid)).stat().st_size / 1e6)
    except OSError:
        s["size_mb"] = None
    meta = sp.work / "meta.json"
    if meta.exists():
        m = json.loads(meta.read_text())
        s.update(fps=m["fps"], start=m["start"], end=m["end"])
    return s


def build_missing_proxies() -> None:
    """Browser previews for videos that have none (labelling needs to play them); one at a time, low priority."""
    size = lambda x: Path(game().video_for(x)).stat().st_size if Path(game().video_for(x)).exists() else 0
    for sid in sorted(game().sets(), key=size):  # short ones first: they are watchable in a minute
        try:
            src, dst = Path(game().video_for(sid)), proxies() / f"{sid}.mp4"
            if not src.exists() or dst.exists():
                continue
            tmp = dst.with_suffix(".part.mp4")
            r = subprocess.run(["nice", ffmpeg(), "-y", "-hide_banner", "-loglevel", "error", "-i", str(src), "-vf", "scale=960:-2",
                                "-c:v", "libx264", "-preset", "veryfast", "-crf", "28", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "96k",
                                "-movflags", "+faststart", str(tmp)])
            if r.returncode == 0:
                tmp.replace(dst)
        except (OSError, KeyError):
            continue


@app.get("/healthz")
def healthz():
    return {"ok": True}


@app.on_event("startup")
def _startup():
    auth.bootstrap()
    scan()
    threading.Thread(target=build_missing_proxies, daemon=True).start()


@app.get("/api/sets")
def api_sets():
    scan()
    g = game()
    return [set_state(s) for s in g.sets() if Path(g.video_for(s)).exists()]


@app.get("/api/sets/{sid}/results")
def api_results(sid: str):
    g = game()
    g.set_config(sid)
    out = home() / "output" / GAME_ID
    sp = g.set(sid)
    st = set_state(sid)
    cands = read_csv(sp.work / "candidates.csv")
    fps = st.get("fps") or 30.0
    for c in cands:
        c["time_s"] = round(c["frame"] / fps, 2)
    return {"state": st, "rallies": read_csv(out / f"{sid}_ball_rallies.csv"),
            "touches": read_csv(out / f"{sid}_ball_touches.csv"), "touch_log": read_csv(out / f"{sid}_ball_touch_log.csv"),
            "stats": read_csv(out / f"{sid}_ball_stats.csv"), "candidates": cands}


@app.get("/api/sets/{sid}/xlsx")
def api_xlsx(sid: str):
    g = game()
    out = home() / "output" / GAME_ID
    sp = g.set(sid)
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        wrote = False
        for title, p in [("Rallies", out / f"{sid}_ball_rallies.csv"), ("Touches", out / f"{sid}_ball_touches.csv"),
                         ("Team stats", out / f"{sid}_ball_stats.csv"), ("Candidates", sp.work / "candidates.csv")]:
            if p.exists():
                pd.read_csv(p).to_excel(xw, sheet_name=title, index=False)
                wrote = True
        if not wrote:
            pd.DataFrame({"note": ["no results yet"]}).to_excel(xw, sheet_name="Empty", index=False)
    return Response(buf.getvalue(), media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    headers={"Content-Disposition": f'attachment; filename="{re.sub(r"[^A-Za-z0-9]+", "_", set_label(sid)).strip("_").lower()}_data.xlsx"'})


@app.get("/api/sets/{sid}/overlay")
def api_overlay(sid: str):
    """What the analysis view draws over the video: the ball near each rally, and the player (box, shirt number) at each touch."""
    from .who import vote

    g = game()
    g.set_config(sid)
    out, sp = home() / "output" / GAME_ID, g.set(sid)
    meta = json.loads((sp.work / "meta.json").read_text())
    fps = meta["fps"]
    res = {"w": meta["width"], "h": meta["height"], "fps": fps, "ball": [], "touches": []}
    rp, bp = out / f"{sid}_ball_rallies.csv", sp.work / "balls_vballnet.csv"
    if rp.exists() and bp.exists():
        R, B = pd.read_csv(rp), pd.read_csv(bp).drop_duplicates("frame")
        keep = np.zeros(len(B), bool)
        for r in R.itertuples():
            keep |= B.frame.between((r.start_s - 1.5) * fps, (r.end_s + 1.5) * fps).to_numpy()
        B = B[keep]
        res["ball"] = [[int(f), int(x), int(y)] for f, x, y in zip(B.frame, B.x, B.y)]
    pf, tf = out / f"{sid}_ball_players.csv", out / f"{sid}_ball_touches.csv"
    if pf.exists() and tf.exists():
        P, T = pd.read_csv(pf), pd.read_csv(tf)
        team = dict(zip(T.frame, T.decoded_team))
        known = set(vote(P))
        for r in P.itertuples():
            num = int(r.number) if pd.notna(r.number) and int(r.number) in known and r.conf >= 0.3 else None
            res["touches"].append({"f": int(r.frame), "box": [int(r.x1), int(r.y1), int(r.x2), int(r.y2)],
                                   "team": team.get(r.frame), "number": num})
    return res


@app.get("/api/sets/{sid}/video")
def api_video(sid: str, kind: str = "preview"):
    """Browser-playable video (HEVC originals are not): the H.264 preview, or the rendered rally cut."""
    out = home() / "output" / GAME_ID
    if kind == "render":
        p = out / f"{sid}_ball_actions.web.mp4"
        raw = out / f"{sid}_ball_actions.mp4"
        if raw.exists() and (not p.exists() or p.stat().st_mtime < raw.stat().st_mtime):
            subprocess.run([ffmpeg(), "-y", "-loglevel", "error", "-i", str(raw), "-c:v", "libx264", "-preset",
                            "veryfast", "-crf", "26", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(p)], check=False)
    elif kind == "reel":
        p = out / f"{match_of(sid)}_reel.mp4"
    else:
        p = proxies() / f"{sid}.mp4"
    if not p.exists():
        raise HTTPException(404, "not available yet; run the analysis first")
    return FileResponse(p, media_type="video/mp4")


# ------------------------------------------------------------------ actions

@app.post("/api/link")
async def api_link(req: Request):
    b = await req.json()
    url, role = b.get("url", "").strip(), b.get("role", "game")
    if not re.match(r"https?://", url) or role not in ROLES:
        raise HTTPException(400, "need an http(s) link and role training|game")
    j = new_job("download", f"download {url[:60]}")
    threading.Thread(target=download, args=(j, url, role), daemon=True).start()
    return j


@app.put("/api/upload")
async def api_upload(request: Request, name: str, role: str = "game", match: str = ""):
    if role not in ROLES or Path(name).suffix.lower() not in VIDEO_EXT:
        raise HTTPException(400, "bad role or file type")
    d = uploads() / role
    d.mkdir(exist_ok=True)
    dst = d / (slug(name) + Path(name).suffix.lower())
    with open(str(dst) + ".part", "wb") as f:
        async for chunk in request.stream():
            f.write(chunk)
    Path(str(dst) + ".part").replace(dst)
    sid = register(dst, role)
    if match.strip():
        assign_match(sid, match.strip())
    return {"set": sid}


@app.post("/api/sets/{sid}/run")
async def api_run(sid: str, req: Request):
    game().set_config(sid)
    b = await req.json()
    if any(j["state"] == "running" and j["kind"] == "run" and j["set"] == sid for j in JOBS.values()):
        raise HTTPException(409, "already running for this video")
    j = new_job("run", f"analyse {sid}", sid)
    threading.Thread(target=run_pipeline, args=(j, sid, b.get("start_s"), b.get("end_s"), bool(b.get("render", True))),
                     daemon=True).start()
    return j


@app.post("/api/sets/{sid}/reel")
def api_reel(sid: str):
    """New hype reel (another song / take each time)."""
    game().set_config(sid)
    if any(j["state"] == "running" and j["kind"] == "reel" and j["set"] == sid for j in JOBS.values()):
        raise HTTPException(409, "already making a reel for this video")
    j = new_job("reel", f"reel {sid}", sid)
    threading.Thread(target=lambda: finish(j, sh(j, cli("reel", GAME_ID, sid, "--seed", str(time.time())), "hype reel")),
                     daemon=True).start()
    return j


@app.post("/api/players/{pid}/reel")
def api_player_reel(pid: int):
    """Highlight reel of one player: only rallies their team won (checked against the scoresheet) that they touched."""
    if any(j["state"] == "running" and j["kind"] == "reel" and j.get("player") == pid for j in JOBS.values()):
        raise HTTPException(409, "already making a reel for this player")
    j = new_job("reel", f"player reel {pid}", None, player=pid)
    threading.Thread(target=lambda: finish(j, sh(j, cli("reel", GAME_ID, "--player", str(pid), "--seed", str(time.time())), "player reel")),
                     daemon=True).start()
    return j


from .actions import legal_score, our_team_is_a, rally_reasons, set_end_index, set_target  # noqa: E402


def match_sets(mid: str) -> list[str]:
    g = game()
    return [x for x in g.sets() if g.set_config(x).get("match") == mid]


def human_labels(sid: str) -> pd.DataFrame:
    """One row per hand-labelled touch (the anchor of each label group)."""
    f = game().root / f"{sid}_touch_labels.csv"
    if not f.exists():
        return pd.DataFrame(columns=["frame", "label", "team"])
    h = pd.read_csv(f)
    h["group"] = h["group"].fillna(h.frame) if "group" in h else h.frame
    return h[h.frame == h.group][["frame", "label", "team"]]


def our_labels(sid: str, fps: float) -> pd.DataFrame:
    """Hand labels name sides (A = near); the match views want A = our team."""
    return our_team_is_a(human_labels(sid), "team", fps, game().set_config(sid).get("far", []))


def touch_entries(t: pd.DataFrame, H: pd.DataFrame, a: int, b: int, fps: float, nums: dict | None = None,
                  names: dict | None = None) -> list[dict]:
    """Touches of a rally: the model's, overridden by hand labels within 0.8 s, plus hand-labelled touches the model missed."""
    H = H[(H.frame >= a) & (H.frame <= b) & (H.label != "ignore")]
    used, out = set(), []
    for x in t.itertuples():
        near = H[(H.frame - x.frame).abs() <= 0.8 * fps]
        e = {"frame": int(x.frame), "time_s": round(x.frame / fps, 2), "action": x.decoded, "team": x.decoded_team,
             "flag": bool(x.disagree), "human": False, "removed": False, "added": False}
        if len(near):
            h = near.iloc[(near.frame - x.frame).abs().argmin()]
            used.add(int(h.frame))
            e.update(human=True, removed=h.label == "no-touch", **({} if h.label == "no-touch" else {"action": h.label, "team": h.team}))
        out.append(e)
    for h in H.itertuples():
        if int(h.frame) not in used and h.label not in ("no-touch", "point"):
            out.append({"frame": int(h.frame), "time_s": round(h.frame / fps, 2), "action": h.label, "team": h.team,
                        "flag": False, "human": True, "removed": False, "added": True})
    nums, names = nums or {}, names or {}
    for e in out:  # shirt number only exists for the near team (see who.py)
        f = next((q for q in range(e["frame"] - 3, e["frame"] + 4) if q in nums), None)
        e["number"] = nums[f] if f is not None and e["team"] == "A" else None
        e["player"] = names.get(e["number"])
    return sorted(out, key=lambda e: e["frame"])


def shirt_numbers(mid: str) -> tuple[dict, dict]:
    """({set: {frame: number}}, {number: name}): the numbers read at least twice in the match (and on the
    scoresheet roster if there is one) and the roster's names."""
    from .who import vote

    out = home() / "output" / GAME_ID
    names = roster_of(mid)
    P = {sid: pd.read_csv(out / f"{sid}_ball_players.csv") for sid in match_sets(mid) if (out / f"{sid}_ball_players.csv").exists()}
    if not P:
        return {}, names
    keep = set(vote(pd.concat(P.values())))
    keep = {n for n in keep if n in names} if names else keep
    return {sid: {int(r.frame): int(r.number) for r in p.itertuples() if r.number in keep} for sid, p in P.items()}, names


def match_rallies(mid: str) -> list[dict]:
    """All rallies of a match in order, numbered across its videos (same numbering as the clips),
    with the touches of each and the running match score."""
    out = home() / "output" / GAME_ID
    g = game()
    rows, offset, score = [], 0, {"A": 0, "B": 0}
    nums, names = shirt_numbers(mid)
    for pos, sid in enumerate(match_sets(mid), 1):
        rp, tp = out / f"{sid}_ball_rallies.csv", out / f"{sid}_ball_touches.csv"
        if not rp.exists():
            continue
        R = fixes.apply(sid, pd.read_csv(rp))
        why = rally_reasons(R, pos)
        T = pd.read_csv(tp) if tp.exists() else pd.DataFrame(columns=["frame", "decoded", "decoded_team"])
        if "disagree" not in T:
            T["disagree"] = False
        fps = json.loads((g.set(sid).work / "meta.json").read_text())["fps"]
        H = our_labels(sid, fps)
        for i, r in enumerate(R.itertuples()):
            if r.winner in score and not r.ignore:
                score[r.winner] += 1
            nxt = float(R.start_s.iloc[i + 1]) if i + 1 < len(R) else None
            t = T[(T.frame >= int(r.start_s * fps) - 1) & (T.frame <= int(r.end_s * fps) + 1)]
            rows.append({"n": int(r.rally) + offset, "set": sid, "rally": int(r.rally), "start_s": float(r.start_s),
                         "end_s": float(r.end_s), "serving_team": r.serving_team, "touches": int(r.touches),
                         "sequence": r.sequence, "winner": r.winner if r.winner in score else None, "end": r.end,
                         "review": why[i], "next_start_s": nxt, "ignore": bool(r.ignore), "fixed": bool(r.fixed), "reviewed": bool(r.reviewed), "added": bool(r.added),
                         "score_A": score["A"], "score_B": score["B"],
                         "clip_a": max(0.0, float(r.start_s) - 4.0), "fps": fps,
                         "touch_list": touch_entries(t, H, int((r.start_s - 1) * fps),
                                                     int(min(r.end_s + 3, (nxt - 2) if nxt else 1e9) * fps), fps,
                                                     nums.get(sid), names)})
        offset += int(R.rally.max())
    return rows


@app.get("/api/matches")
def api_matches():
    """Matches (videos grouped by the match they were assigned to) with scores, reel and top clips."""
    g = game()
    out = home() / "output" / GAME_ID
    res = []
    for mid, m in g.load().get("matches", {}).items():
        sets = match_sets(mid)
        if not sets:
            continue
        rallies = with_flags(mid, match_rallies(mid))
        videos = []
        for sid in sets:
            rs = [r for r in rallies if r["set"] == sid]
            videos.append({"id": sid, "label": set_label(sid), "analysed": bool(rs), "rallies": sum(1 for r in rs if not r["ignore"]),
                           "actual": g.set_config(sid).get("winner"), "flags": sum(1 for r in rs if r["flag"]),
                           "score_A": rs[-1]["score_A"] if rs else None, "score_B": rs[-1]["score_B"] if rs else None})
        prev = {"A": 0, "B": 0}
        for v in videos:
            if v["analysed"]:
                v["score_A"], v["score_B"], prev = v["score_A"] - prev["A"], v["score_B"] - prev["B"], {"A": v["score_A"], "B": v["score_B"]}
        out_dir = home() / "output" / GAME_ID
        for i, v in enumerate(videos, 1):  # counted score that no finished set can have: the analysis missed or invented rallies
            target = set_target(i)
            rp = out_dir / f"{v['id']}_ball_rallies.csv"
            full = pd.read_csv(rp) if rp.exists() else None
            end = set_end_index(full, target) if full is not None else None
            v["after_end"] = len(full) - end - 1 if end is not None else 0
            v["review"] = (f"counted {v['score_A']}-{v['score_B']}; a set ends at {target} with a two-point lead"
                           if v["analysed"] and not legal_score(v["score_A"], v["score_B"], target) else None)
        sd = ((sheet.get(mid) or {}).get("data") or {}).get("sets", [])
        for i, v in enumerate(videos):  # the scoresheet's result beats the rally count
            if i < len(sd) and sd[i]["score_A"] is not None:
                v["sheet"] = [sd[i]["score_A"], sd[i]["score_B"]]
                v["review"] = None if legal_score(*v["sheet"], set_target(i + 1)) else f"sheet says {v['sheet'][0]}-{v['sheet'][1]}"
        for v in videos:  # winner by rally count, to compare with the real result
            v["counted"] = ("A" if v["score_A"] > v["score_B"] else "B" if v["score_B"] > v["score_A"] else None) if v["analysed"] else None
        won = [v["actual"] for v in videos if v["actual"]]
        names = team_names(sets[0])
        res.append({"id": mid, "games_A": won.count("A"), "games_B": won.count("B"), "games_decided": len(won), "to_review": sum(1 for v in videos if v["review"]), "rallies_to_review": sum(1 for r in rallies if r["flag"]), "name": match_name(mid), "title": m.get("title", mid), "date": m.get("date"), "teams": names,
                    "videos": videos, "rallies": sum(1 for r in rallies if not r["ignore"]),
                    "score_A": rallies[-1]["score_A"] if rallies else 0, "score_B": rallies[-1]["score_B"] if rallies else 0,
                    "reel": (out / f"{mid}_reel.mp4").exists(), "clips": read_csv(out / f"{mid}_clips" / "clips.csv"),
                    "first_set": sets[0]})
    return sorted(res, key=lambda m: m["date"] or "", reverse=True)


def with_flags(mid: str, rows: list[dict]) -> list[dict]:
    """One flag per rally: with a scoresheet for its video, flagged only if it disagrees with the sheet or is not
    on it; without one, the analysis's own doubts. Anything reviewed by hand has no flag."""
    from .sheet import compare, get as get_sheet

    cmp = compare(mid, rows)
    st = cmp["rallies"]
    covered = {c["set"] for c in cmp["sets"]}
    out = []
    for r in rows:
        info = st.get(r["n"])
        if r["added"]:
            why = "added from the scoresheet: check the video time"
        elif r["set"] in covered:
            why = {"mismatch": "does not agree with the scoresheet", "extra": "not on the scoresheet"}.get((info or {}).get("status"))
        else:
            why = "; ".join(r["review"]) or None
        out.append({**r, "sheet": (info or {}).get("status"), "sheet_info": info,
                    "flag": bool(why) and not r["reviewed"] and not r["ignore"], "flag_why": why})
    return out


@app.get("/api/matches/{mid}/rallies")
def api_match_rallies(mid: str):
    return with_flags(mid, match_rallies(mid))


@app.put("/api/matches/{mid}/rally/{n}/fix")
async def api_rally_fix(mid: str, n: int, req: Request):
    """Correct a rally: {winner: A|B|null, serving_team: A|B, ignore: bool}, or {clear: true}."""
    b = await req.json()
    r = next((x for x in match_rallies(mid) if x["n"] == n), None)
    if r is None:
        raise HTTPException(404)
    if b.get("winner") not in (None, "A", "B") or b.get("serving_team") not in (None, "A", "B"):
        raise HTTPException(400, "winner and serving_team must be A or B")
    fixes.save(r["set"], r["start_s"], None if b.get("clear") else {k: b[k] for k in b if k in ("winner", "serving_team", "ignore", "reviewed")})
    return {"ok": True}


@app.get("/api/matches/{mid}/rally/{n}.mp4")
def api_rally_clip(mid: str, n: int):
    """The point as a video: serve to a moment after the last touch, cut on first request and kept."""
    r = next((x for x in match_rallies(mid) if x["n"] == n), None)
    if r is None:
        raise HTTPException(404)
    out = home() / "output" / GAME_ID / f"{mid}_rallies"
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"rally_{n}_{int(r['start_s'])}_v2.mp4"
    if not p.exists():  # serve preparation before, the point after; never into the next rally's serve
        a, b = max(0.0, r["start_s"] - 4.0), r["end_s"] + 6.0
        if r["next_start_s"]:
            b = max(r["end_s"] + 2.5, min(b, r["next_start_s"] - 2.5))
        tmp = p.with_suffix(".part.mp4")
        subprocess.run([ffmpeg(), "-y", "-loglevel", "error", "-ss", f"{a:.2f}", "-t", f"{b - a:.2f}", "-i",
                        game().video_for(r["set"]), "-vf", "scale=960:-2", "-c:v", "libx264", "-preset", "veryfast",
                        "-crf", "26", "-pix_fmt", "yuv420p", "-c:a", "aac", "-movflags", "+faststart", str(tmp)], check=True)
        tmp.replace(p)
    return FileResponse(p, media_type="video/mp4")


def match_players(mid: str) -> dict:
    """Near-team touches per shirt number from `theia who`. Numbers read fewer than 2 times in the whole
    match are dropped as OCR noise; touches whose number was not readable count only towards coverage.
    A rally's last touch decides: by the near team in a rally it won = kill (attack) or ace (serve, <= 2 touches);
    in a rally it lost = an error of that touch's type."""
    from .who import vote

    out = home() / "output" / GAME_ID
    parts = [(sid, pd.read_csv(out / f"{sid}_ball_players.csv")) for sid in match_sets(mid)
             if (out / f"{sid}_ball_players.csv").exists() and (out / f"{sid}_ball_touches.csv").exists()]
    if not parts:
        return {}
    keep = vote(pd.concat([p for _, p in parts]))
    names = roster_of(mid)
    if names:  # the scoresheet says which numbers exist on the team: a read of any other number is noise
        keep = {n: c for n, c in keep.items() if n in names}
    res, total, read = {}, 0, 0
    fresh = lambda: {"touches": 0, "actions": {}, "kills": 0, "aces": 0, "errors": {}}
    for sid, p in parts:
        R, T = pd.read_csv(out / f"{sid}_ball_rallies.csv"), pd.read_csv(out / f"{sid}_ball_touches.csv")
        fps = json.loads((game().set(sid).work / "meta.json").read_text())["fps"]
        num = {int(r.frame): int(r.number) for r in p.itertuples() if r.number in keep}
        total += len(p)
        read += len(num)
        for r in p[p.number.isin(keep)].itertuples():
            d = res.setdefault(int(r.number), fresh())
            d["touches"] += 1
            d["actions"][r.action] = d["actions"].get(r.action, 0) + 1
        for r in R.itertuples():
            t = T[(T.frame >= int(r.start_s * fps) - 1) & (T.frame <= int(r.end_s * fps) + 1)].sort_values("frame")
            if t.empty or r.winner not in ("A", "B"):
                continue
            last, first = t.iloc[-1], t.iloc[0]
            n_last, n_first = num.get(int(last.frame)), num.get(int(first.frame))
            if last.decoded_team == "A" and n_last is not None:
                d = res.setdefault(n_last, fresh())
                if r.winner == "A" and last.decoded == "attack":
                    d["kills"] += 1
                if r.winner == "B":
                    d["errors"][last.decoded] = d["errors"].get(last.decoded, 0) + 1
            if r.winner == "A" and r.serving_team == "A" and r.touches <= 2 and n_first is not None:
                res.setdefault(n_first, fresh())["aces"] += 1
    return {"coverage": [read, total], "names": {n: names[n] for n in res if names.get(n)},
            "numbers": dict(sorted(res.items(), key=lambda kv: -kv[1]["touches"]))}


@app.get("/api/matches/{mid}/analytics")
def api_analytics(mid: str):
    """Team analytics for a match from its rallies (A = near the camera), plus the near team's
    per-number touches when `theia who` has run."""
    rows = [r for r in match_rallies(mid) if not r["ignore"]]
    teams = team_names(match_sets(mid)[0]) if match_sets(mid) else {"A": "A", "B": "B"}
    st = {k: {"points": 0, "points_serving": 0, "rallies_serving": 0, "points_receiving": 0, "rallies_receiving": 0,
              "kills": 0, "block_points": 0, "quick_serve_points": 0, "serve_errors": 0, "errors": {},
              "actions": {}, "longest_streak": 0} for k in "AB"}
    streak = {"A": 0, "B": 0}
    for r in rows:
        w, srv = r["winner"], r["serving_team"]
        rec = "B" if srv == "A" else "A"
        st[srv]["rallies_serving"] += 1
        st[rec]["rallies_receiving"] += 1
        live = [t for t in r["touch_list"] if not t["removed"]]
        for t in live:
            a = st[t["team"]]["actions"] if t["team"] in st else {}
            a[t["action"]] = a.get(t["action"], 0) + 1
        for k in "AB":
            streak[k] = streak[k] + 1 if w == k else 0
            st[k]["longest_streak"] = max(st[k]["longest_streak"], streak[k])
        if w:
            st[w]["points"] += 1
            st[w]["points_serving" if w == srv else "points_receiving"] += 1
            last = live[-1] if live else None
            if last and last["team"] == w and last["action"] == "attack":
                st[w]["kills"] += 1
            if last and last["team"] == w and last["action"] == "block":
                st[w]["block_points"] += 1
            if w == srv and r["touches"] <= 2:
                st[w]["quick_serve_points"] += 1
            if w == rec and r["touches"] <= 1:  # the serve was the only touch and the other team got the point
                st[srv]["serve_errors"] += 1
            if last and last["team"] in st and last["team"] != w:  # the losing team made the last touch
                e = st[last["team"]]["errors"]
                e[last["action"]] = e.get(last["action"], 0) + 1
    longest = max(rows, key=lambda r: r["touches"], default=None)
    return {"teams": teams, "rallies": len(rows), "decided": sum(1 for r in rows if r["winner"]), "stats": st,
            "avg_touches": round(sum(r["touches"] for r in rows) / len(rows), 1) if rows else 0,
            "longest": {"n": longest["n"], "touches": longest["touches"]} if longest else None,
            "lead": [r["score_A"] - r["score_B"] for r in rows],
            "players": match_players(mid)}


@app.get("/api/matches/{mid}/highlights")
def api_highlights(mid: str):
    """The match's highlight clips with who is in them (shirt number, name) and what they are (kill, attack, block, ...)."""
    out = home() / "output" / GAME_ID
    nums, names = shirt_numbers(mid)
    res = []
    bad = fixes.rejected(mid)
    for c in read_csv(out / f"{mid}_clips" / "clips.csv"):
        sid, pk = c["set"], float(c["peak_s"])
        if any(x["set"] == sid and abs(x["time_s"] - pk) < 0.5 for x in bad):
            continue
        tp = out / f"{sid}_ball_touches.csv"
        fps = json.loads((game().set(sid).work / "meta.json").read_text())["fps"]
        T = pd.read_csv(tp) if tp.exists() else pd.DataFrame(columns=["frame", "decoded", "decoded_team"])
        near = T[(T.decoded_team == "A") & ((T.frame / fps - pk).abs() < 1.2)]
        kind = "kill" if c.get("kill") else (near.iloc[(near.frame / fps - pk).abs().argmin()].decoded if len(near) else "attack")
        pf = out / f"{sid}_ball_players.csv"
        who = []
        if pf.exists() and tp.exists():  # only those in contact with the ball at the highlighted moment
            from .who import player_touches

            P = pd.read_csv(pf)
            who = sorted(n for n in set(nums.get(sid, {}).values())
                         if (player_touches(P, T, n).time_s - pk).abs().le(0.8).any())
        res.append({"file": c["file"], "rally": c["match_rally"], "type": kind, "numbers": who,
                    "players": [{"number": n, "name": names.get(n)} for n in who]})
    return res


@app.post("/api/matches/{mid}/highlights/{name}/reject")
def api_reject_highlight(mid: str, name: str):
    """This clip is not the near team's attack: never use that moment in clips or reels (takes effect on the next cut)."""
    c = next((x for x in read_csv(home() / "output" / GAME_ID / f"{mid}_clips" / "clips.csv") if x["file"] == name), None)
    if c is None or not re.fullmatch(r"[\w.-]+", mid):
        raise HTTPException(404)
    fixes.reject(mid, c["set"], float(c["peak_s"]))
    return {"ok": True}


@app.get("/api/matches/{mid}/reel")
def api_match_reel(mid: str):
    if not re.fullmatch(r"[\w.-]+", mid) or not (p := home() / "output" / GAME_ID / f"{mid}_reel.mp4").exists():
        raise HTTPException(404)
    return FileResponse(p, media_type="video/mp4")


@app.get("/api/matches/{mid}/clips/{name}")
def api_clip(mid: str, name: str):
    if not re.fullmatch(r"[\w.-]+", mid) or not re.fullmatch(r"clip_\d+_rally\d+\.mp4", name):
        raise HTTPException(404)
    p = home() / "output" / GAME_ID / f"{mid}_clips" / name
    if not p.exists():
        raise HTTPException(404)
    return FileResponse(p, media_type="video/mp4")


def set_winner(sid: str, w: str | None) -> None:
    """Who really won this game (video): "A" (near team), "B", or None to clear."""
    g = game()
    cfg = g.load()
    g.set_config(sid)
    cfg["sets"][sid]["winner"] = w
    if w is None:
        cfg["sets"][sid].pop("winner")
    g.save(cfg)


@app.put("/api/sets/{sid}/winner")
async def api_set_winner(sid: str, req: Request):
    """Who really won this game (video): "A" (near team), "B", or empty to clear. Used to check the analysis."""
    w = (await req.json()).get("winner") or None
    if w not in (None, "A", "B"):
        raise HTTPException(400, "winner must be A, B or empty")
    set_winner(sid, w)
    return {"ok": True}


def assign_match(sid: str, title: str) -> None:
    """Put a video into a match ("DUWO08 vs WSV"); the first name of "X vs Y" is our team.
    An empty title makes it untagged again."""
    g = game()
    cfg = g.load()
    g.set_config(sid)
    if title:
        date = video_date(g.video_for(sid))  # same teams on another day (a rematch, another league) is another match
        mid = re.sub(r"[^A-Za-z0-9]+", "_", title).strip("_").lower() + "_" + date
        cfg.setdefault("matches", {})[mid] = {"title": title, "date": date,
                                              "us": re.split(r"\s+vs\.?\s+", title, flags=re.I)[0]}
        cfg["sets"][sid]["match"] = mid
    else:
        cfg["sets"][sid].pop("match", None)
    g.save(cfg)


@app.put("/api/sets/{sid}/match")
async def api_set_match(sid: str, req: Request):
    assign_match(sid, ((await req.json()).get("title") or "").strip())
    return {"ok": True}


@app.post("/api/sets/{sid}/clips")
def api_make_clips(sid: str):
    game().set_config(sid)
    if any(j["state"] == "running" and j["kind"] == "clips" and j["set"] == sid for j in JOBS.values()):
        raise HTTPException(409, "already cutting clips for this video")
    j = new_job("clips", f"clips {match_of(sid)}", sid)
    threading.Thread(target=lambda: finish(j, sh(j, cli("clips", GAME_ID, sid), "hype clips")), daemon=True).start()
    return j


@app.post("/api/train")
def api_train():
    """Re-run the classifier over every analysed or candidate set: training happens inside `actions`."""
    g = game()
    ready = [s for s in g.sets() if (g.set(s).work / "candidates.csv").exists()]
    if not ready:
        raise HTTPException(400, "no videos have candidates yet")
    j = new_job("train", "train + predict all videos")

    def go():
        ok = sh(j, cli("actions", GAME_ID, "--holdout"), "train per video, hold-out (honest numbers)")
        ok = ok and sh(j, cli("actions", GAME_ID), "train on everything, predict all")
        finish(j, ok)

    threading.Thread(target=go, daemon=True).start()
    return j


@app.get("/api/jobs")
def api_jobs():
    now = time.time()
    return [{**{k: v for k, v in j.items() if k != "pid"}, "elapsed": round((j["ended"] or now) - j["started"])}
            for j in sorted(JOBS.values(), key=lambda j: -j["started"])][:30]


@app.get("/api/jobs/{jid}/log")
def api_job_log(jid: str):
    j = JOBS.get(jid)
    if not j:
        raise HTTPException(404)
    p = Path(j["log"])
    txt = p.read_text(errors="replace") if p.exists() else ""
    return Response(txt[-20000:], media_type="text/plain")


@app.post("/api/jobs/{jid}/stop")
def api_job_stop(jid: str):
    import os
    import signal

    j = JOBS.get(jid)
    if j and j["state"] == "running" and j.get("pid"):
        try:
            os.kill(j["pid"], signal.SIGTERM)
        except ProcessLookupError:
            pass
        finish(j, False)
    return {"ok": True}


# ------------------------------------------------------------------ labelling

def flagged_spans(sid: str) -> list[tuple[float, float, str]]:
    """(from_s, to_s, reasons) of the rallies of a video that need a human look, with room before for a missed serve."""
    rp = home() / "output" / GAME_ID / f"{sid}_ball_rallies.csv"
    mid = match_of(sid)
    if not rp.exists():
        return []
    R = pd.read_csv(rp)
    pos = match_sets(mid).index(sid) + 1 if sid in match_sets(mid) else 1
    return [(float(r.start_s) - 5.0, float(r.end_s) + 2.0, ", ".join(w)) for r, w in zip(R.itertuples(), rally_reasons(R, pos)) if w]


@app.get("/api/label/next")
def api_label_next(skip: str = ""):
    """The next candidate to label over all videos: where the image and trajectory models disagree first, then
    the least certain; videos not analysed yet come last, in order. `skip` = comma list of set/frame."""
    from .actions import split_of

    g = game()
    skipped = set(skip.split(","))
    best, total, done, waiting = None, 0, 0, 0
    for sid in g.sets():
        cands = g.set(sid).work / "candidates.csv"
        if not cands.exists():
            continue
        if not (proxies() / f"{sid}.mp4").exists():  # nothing to play yet: counted, not offered
            waiting += 1
            continue
        c = pd.read_csv(cands).sort_values("frame").drop_duplicates("frame")
        lab = g.root / f"{sid}_touch_labels.csv"
        have = set(pd.read_csv(lab).frame) if lab.exists() else set()
        total, done = total + len(c), done + len(c[c.frame.isin(have)])
        todo = c[~c.frame.isin(have) & ~(sid + "/" + c.frame.astype(str)).isin(skipped)]
        if todo.empty:
            continue
        flagged = flagged_spans(sid)
        u = g.set(sid).work / "uncertainty.csv"
        if u.exists():
            todo = todo.merge(pd.read_csv(u), on="frame", how="left")
        for col, val in (("disagree", False), ("uncertainty", -1.0)):
            if col not in todo:
                todo[col] = val
        todo["disagree"] = todo.disagree.fillna(False).astype(bool)
        fps0 = set_state(sid).get("fps") or 30.0
        todo["review"] = ""
        for a0, b0, why0 in flagged:  # candidates in a rally that needs a human look come first
            todo.loc[(todo.frame >= a0 * fps0) & (todo.frame <= b0 * fps0), "review"] = why0
        if "img_action" in todo:  # both views say touch but name different ones: the most useful to label
            typed = todo.disagree & (todo.img_action != "no-touch") & (todo.traj_action != "no-touch")
        else:
            typed = pd.Series(False, index=todo.index)
        todo["typed"] = typed
        todo["rank"] = typed * 3 + todo.disagree * 2 + todo.uncertainty.fillna(-1.0) + (todo.review != "") * 10
        r = todo.sort_values(["rank", "frame"], ascending=[False, True]).iloc[0]
        if best is None or r["rank"] > best[1]["rank"]:
            best = (sid, r)
    if best is None:
        return {"preparing": waiting, "total": total, "labelled": done} if waiting else {"done": True, "total": total, "labelled": done}
    sid, r = best
    fps = set_state(sid).get("fps") or 30.0
    why = (f"rally flagged: {r.review}" if r.review else f"models disagree on the touch: image says {r.img_action}, ball path says {r.traj_action}" if r.typed
           else f"models disagree: image says {r.img_action}, ball path says {r.traj_action}" if r.disagree
           else f"model unsure ({round(100 * (1 - r.uncertainty))}% sure of {r.action})" if r.uncertainty >= 0 else "next in order")
    pred = None
    if r.uncertainty >= 0:  # the model's own opinion of this candidate, drawn over the video
        pa = r.get("p_a")
        pred = {"action": r.action, "certainty": round(float(r.get("action_p", 1 - r.uncertainty)), 3),
                "team": None if pa is None or pd.isna(pa) else ("A" if pa >= 0.5 else "B"),
                "team_certainty": None if pa is None or pd.isna(pa) else round(float(max(pa, 1 - pa)), 3),
                "image": r.img_action, "path": r.traj_action}
    return {"set": sid, "label": set_label(sid), "frame": int(r.frame), "time_s": round(r.frame / fps, 2),
            "xy": r.get("image_xy"), "total": total, "labelled": done, "why": why, "pred": pred,
            "split": str(split_of(sid, [r.frame], fps)[0])}


@app.get("/api/sets/{sid}/ball")
def api_ball(sid: str, t: float, span: float = 1.4):
    """Ball boxes (source pixels) around time t, to draw over the labelling video, plus the source size."""
    sp = game().set(sid)
    m = json.loads((sp.work / "meta.json").read_text())
    b = pd.read_csv(sp.work / "balls_vballnet.csv")
    f0, f1 = (t - span) * m["fps"], (t + span) * m["fps"]
    b = b[(b.frame >= f0) & (b.frame <= f1)]
    return {"w": m["width"], "h": m["height"], "fps": m["fps"],
            "balls": [{"t": round(r.frame / m["fps"], 3), "x": r.x, "y": r.y, "w": r.w, "h": r.h} for r in b.itertuples()]}


@app.get("/api/model/eval")
def api_model_eval():
    """Held-out accuracy of the last `actions` run (validation and test minutes), if there was one."""
    p = home() / "output" / GAME_ID / "model_eval.json"
    return json.loads(p.read_text()) if p.exists() else {}


@app.post("/api/sets/{sid}/label")
async def api_label(sid: str, req: Request):
    b = await req.json()
    label, team = b.get("label"), b.get("team")
    if label not in LABELS + ["point", "ignore"]:
        raise HTTPException(400, "bad label")
    g = game()
    lab = g.root / f"{sid}_touch_labels.csv"
    fps = set_state(sid).get("fps") or 30.0
    f = int(b["frame"])
    old = pd.read_csv(lab) if lab.exists() else pd.DataFrame(columns=["frame", "time_s", "label", "team", "player_id", "group"])
    if "group" not in old:
        old["group"] = old.frame
    old["group"] = old.group.fillna(old.frame)
    frames = [f]
    if label not in ("point", "no-touch"):  # clips that overlap a touch are the same touch; a non-touch may sit beside a real one
        c = pd.read_csv(g.set(sid).work / "candidates.csv").frame
        near = c[(c - f).abs() <= LABEL_SPREAD_S * fps]
        frames += [int(x) for x in near if x != f and x not in set(old.frame)]
    rows = pd.DataFrame([{"frame": x, "time_s": round(x / fps, 2), "label": label,
                          "team": team if label not in ("no-touch", "ignore") else None, "player_id": None, "group": f} for x in frames])
    old = old[(old.frame != f) & (old.group != f)]  # relabelling replaces the touch's whole group
    pd.concat([old, rows], ignore_index=True).sort_values("frame").to_csv(lab, index=False)
    return {"ok": True, "labelled": len(frames)}


@app.delete("/api/sets/{sid}/label/{frame}")
def api_label_undo(sid: str, frame: int):
    lab = game().root / f"{sid}_touch_labels.csv"
    if lab.exists():
        d = pd.read_csv(lab)
        grp = d.group.fillna(d.frame) if "group" in d else d.frame
        d[(d.frame != frame) & (grp != frame)].to_csv(lab, index=False)  # the touch and its spread copies
    return {"ok": True}


STATIC = Path(__file__).parent / "web_static"


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return (STATIC / ("me.html" if request.state.user["role"] == "player" else "index.html")).read_text()


@app.get("/login", response_class=HTMLResponse)
def login_page():
    return (STATIC / "login.html").read_text()


@app.get("/static/{name}")
def static_file(name: str):
    if name not in ("common.js", "common.css"):
        raise HTTPException(404)
    return FileResponse(STATIC / name, media_type="text/javascript" if name.endswith(".js") else "text/css")


def main(host: str = "0.0.0.0", port: int = 8000):
    import uvicorn

    uvicorn.run(app, host=host, port=port, log_level="warning", proxy_headers=True, forwarded_allow_ips="*")


if __name__ == "__main__":
    main()
