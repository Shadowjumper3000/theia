"""Share links: a random token (stored only as a hash) for one match, rally, clip, or a player's results and clips.
Expiry, optional view limit and passcode, instant revoke. The public page /s/<token> needs no login and can only
reach what the share names; media is checked against the share on every request, so a copied video URL dies with it."""
from __future__ import annotations

import hmac
import re
import secrets
import time
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

from . import db
from .auth import base_url, limit, need, passhash, sha, sign
from .paths import home

router = APIRouter()
STATIC = Path(__file__).parent / "web_static"
MAX_DAYS = 90
KINDS = ("match", "rally", "clip", "pclip", "player")
GONE = HTTPException(410, "this link is expired or was withdrawn")


def valid(tok: str, count: bool = False) -> dict:
    with db.conn() as c:
        r = c.execute("select * from shares where hash=?", (sha(tok),)).fetchone()
        if not r or r["revoked_at"] or r["expires_at"] < time.time() or (r["max_views"] and r["views"] >= r["max_views"]):
            raise GONE
        if count:
            c.execute("update shares set views=views+1 where id=?", (r["id"],))
    import json

    return {**dict(r), "target": json.loads(r["target"])}


def locked(req: Request, s: dict) -> bool:
    return bool(s["pass_hash"]) and not hmac.compare_digest(req.cookies.get(f"sp{s['id']}", ""), sign(s["hash"]))


def check_target(kind: str, t: dict) -> None:
    from . import players, web

    mid = t.get("match")
    if kind in ("match", "rally", "clip", "pclip") and mid not in web.game().load().get("matches", {}):
        raise HTTPException(404, "unknown match")
    if kind == "rally" and not any(r["n"] == t.get("n") for r in web.match_rallies(mid)):
        raise HTTPException(404, "unknown rally")
    if kind in ("clip", "pclip") and not any(c["file"] == t.get("name") for c in web.read_csv(home() / "output" / web.GAME_ID / f"{mid}_clips" / "clips.csv")):
        raise HTTPException(404, "unknown clip")
    if kind in ("pclip", "player"):
        with db.conn() as c:
            if not c.execute("select 1 from players where id=?", (t.get("player_id"),)).fetchone():
                raise HTTPException(404, "unknown player")


@router.post("/api/shares")
async def create(req: Request):
    """{kind, match?, n?, name?, player_id?, days?, max_views?, passcode?} -> {url}. Link shown once, only its hash is kept."""
    u, b = need(req), await req.json()
    kind = b.get("kind")
    if kind not in KINDS:
        raise HTTPException(400, f"kind must be one of {KINDS}")
    t = {k: b[k] for k in ("match", "n", "name", "player_id") if b.get(k) is not None}
    if u["role"] == "player":  # players share only their own results or one of their own clips
        t["player_id"] = u["player_id"]
        if kind not in ("player", "pclip") or not u["player_id"]:
            raise HTTPException(403, "players can share their own results and clips")
        if kind == "pclip":
            from . import players

            if not any(c["match"] == t.get("match") and c["file"] == t.get("name") for c in players.clips_of(u["player_id"], 100)):
                raise HTTPException(403, "not your clip")
    check_target(kind, t)
    days = min(max(float(b.get("days") or 7), 0.04), MAX_DAYS)
    tok, code = secrets.token_urlsafe(16), str(b.get("passcode") or "")
    salt = secrets.token_hex(16) if code else None
    import json

    with db.conn() as c:
        c.execute("insert into shares(hash,kind,target,label,creator,created,expires_at,max_views,pass_hash,pass_salt) values(?,?,?,?,?,?,?,?,?,?)",
                  (sha(tok), kind, json.dumps(t), str(b.get("label", ""))[:80], u["id"], time.time(), time.time() + days * 86400,
                   int(b["max_views"]) if b.get("max_views") else None, passhash(code, salt) if code else None, salt))
    return {"url": f"{base_url()}/s/{tok}", "expires_in_days": days}


@router.get("/api/shares")
def listing(req: Request):
    u = need(req)
    with db.conn() as c:
        rows = c.execute("select id,kind,target,label,created,expires_at,max_views,views,revoked_at,pass_hash is not null as locked,creator from shares"
                         + ("" if u["role"] != "player" else " where creator=?") + " order by id desc",
                         () if u["role"] != "player" else (u["id"],)).fetchall()
    return [dict(r) for r in rows]


@router.delete("/api/shares/{sid}")
def revoke(req: Request, sid: int):
    u = need(req)
    with db.conn() as c:
        r = c.execute("select creator from shares where id=?", (sid,)).fetchone()
        if not r or (u["role"] == "player" and r["creator"] != u["id"]):
            raise HTTPException(404)
        c.execute("update shares set revoked_at=? where id=? and revoked_at is null", (time.time(), sid))
    return {"ok": True}


def content(s: dict) -> dict:
    from . import players, web

    k, t = s["kind"], s["target"]
    out_dir = home() / "output" / web.GAME_ID
    if k in ("match", "rally", "clip"):
        mid = t["match"]
        m = web.game().load()["matches"][mid]
        won = [web.game().set_config(x).get("winner") for x in web.match_sets(mid)]
        head = {"title": web.match_name(mid) or m.get("title"), "date": m.get("date"), "teams": web.team_names(web.match_sets(mid)[0]),
                "games": [won.count("A"), won.count("B")] if any(won) else None}
        if k == "match":
            return {"kind": k, **head, "reel": (out_dir / f"{mid}_reel.mp4").exists(),
                    "clips": [{"key": f"clip/{c['file']}", "rally": c["match_rally"]} for c in web.read_csv(out_dir / f"{mid}_clips" / "clips.csv")],
                    "rallies": [{"key": f"rally/{r['n']}", "n": r["n"], "winner": r["winner"], "score": [r["score_A"], r["score_B"]]}
                                for r in web.match_rallies(mid)]}
        if k == "rally":
            r = next(x for x in web.match_rallies(mid) if x["n"] == t["n"])
            return {"kind": k, **head, "n": t["n"], "winner": r["winner"], "score": [r["score_A"], r["score_B"]], "videos": [f"rally/{t['n']}"]}
        return {"kind": k, **head, "videos": [f"clip/{t['name']}"]}
    with db.conn() as c:
        name = c.execute("select name from players where id=?", (t["player_id"],)).fetchone()["name"]
    if k == "pclip":
        return {"kind": k, "title": name, "videos": [f"pclip/{t['match']}/{t['name']}"]}
    return {"kind": k, "title": name, **players.stats_of(t["player_id"]),
            "clips": [{"key": f"pclip/{c['match']}/{c['file']}", "rally": c["rally"], "actions": c["actions"]} for c in players.clips_of(t["player_id"])]}


def allowed(s: dict, key: str) -> bool:
    from . import players, web

    k, t = s["kind"], s["target"]
    if k == "match":
        out = home() / "output" / web.GAME_ID
        return key == "reel" or (key.startswith("rally/") and key[6:].isdigit() and any(r["n"] == int(key[6:]) for r in web.match_rallies(t["match"]))) \
            or (key.startswith("clip/") and any(c["file"] == key[5:] for c in web.read_csv(out / f"{t['match']}_clips" / "clips.csv")))
    if k == "rally":
        return key == f"rally/{t['n']}"
    if k == "clip":
        return key == f"clip/{t['name']}"
    if k == "pclip":
        return key == f"pclip/{t['match']}/{t['name']}"
    return key.startswith("pclip/") and any(key == f"pclip/{c['match']}/{c['file']}" for c in players.clips_of(t["player_id"], 100))


@router.get("/s/{token}", response_class=HTMLResponse)
def page(req: Request, token: str):
    limit(req, "share", 60)
    valid(token)
    return (STATIC / "share.html").read_text()


@router.get("/api/s/{token}")
def public(req: Request, token: str):
    limit(req, "share", 60)
    s = valid(token, count=False)
    if locked(req, s):
        return {"locked": True}
    s = valid(token, count=True)
    return {"locked": False, "expires_at": s["expires_at"], **content(s)}


@router.post("/api/s/{token}/unlock")
async def unlock(req: Request, token: str):
    limit(req, "unlock", 10)
    s = valid(token)
    code = str((await req.json()).get("code", ""))
    if not s["pass_hash"] or not hmac.compare_digest(passhash(code, s["pass_salt"]), s["pass_hash"]):
        raise HTTPException(403, "wrong passcode")
    resp = JSONResponse({"ok": True})
    resp.set_cookie(f"sp{s['id']}", sign(s["hash"]), max_age=86400, httponly=True, samesite="lax",
                    secure=req.headers.get("x-forwarded-proto") == "https", path="/")
    return resp


@router.get("/s/{token}/v/{key:path}")
def media(req: Request, token: str, key: str):
    from . import web

    limit(req, "media", 300)
    s = valid(token)
    if locked(req, s) or not allowed(s, key):
        raise HTTPException(404)
    t, out = s["target"], home() / "output" / web.GAME_ID
    if key == "reel":
        p = out / f"{t['match']}_reel.mp4"
    elif key.startswith("rally/"):
        return web.api_rally_clip(t["match"], int(key[6:]))
    elif key.startswith("clip/"):
        p = out / f"{t['match']}_clips" / key[5:]
    else:
        _, mid, name = key.split("/", 2)
        p = out / f"{mid}_clips" / name
    if not p.exists() or not re.fullmatch(r"[\w.-]+", p.name):
        raise HTTPException(404)
    return FileResponse(p, media_type="video/mp4")
