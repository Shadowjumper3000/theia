"""Accounts without passwords: an admin creates a person and gets a one-time login link; opening it starts a
session (cookie, 30 days). Everything except the login page, share links and /healthz needs a session.
Writes also need the X-Theia header, which a browser will not send cross-origin without a CORS preflight (CSRF)."""
from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import time
from collections import defaultdict, deque

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, RedirectResponse, Response

from . import db
from .paths import home

router = APIRouter()
SESSION_S = 30 * 86400
LINK_S = 7 * 86400
PUBLIC = ("/login", "/l/", "/s/", "/api/s/", "/healthz", "/static/")
# a player's account: own results and clips, and nothing else
PLAYER_OK = ("/api/me", "/api/logout", "/api/shares", "/static/")
_hits: dict[str, deque] = defaultdict(deque)


def sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def secret() -> bytes:
    p = home() / "data" / "secret.key"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(secrets.token_bytes(32))
        p.chmod(0o600)
    return p.read_bytes()


def base_url() -> str:
    return os.environ.get("THEIA_BASE_URL", "https://theia.davidhoerz.com").rstrip("/")


def client_ip(req: Request) -> str:
    return (req.headers.get("x-forwarded-for", "").split(",")[0].strip() or (req.client.host if req.client else "?"))


def limit(req: Request, bucket: str, n: int, per_s: int = 60) -> None:
    q, now = _hits[f"{bucket}:{client_ip(req)}"], time.time()
    while q and q[0] < now - per_s:
        q.popleft()
    if len(q) >= n:
        raise HTTPException(429, "too many requests, wait a minute")
    q.append(now)


def new_link(user_id: int, days: float = LINK_S / 86400) -> str:
    tok = secrets.token_urlsafe(24)
    with db.conn() as c:
        c.execute("insert into login_links values(?,?,?,null)", (sha(tok), user_id, time.time() + days * 86400))
    return f"{base_url()}/l/{tok}"


def start_session(user_id: int) -> str:
    tok = secrets.token_urlsafe(32)
    with db.conn() as c:
        c.execute("delete from sessions where expires_at<?", (time.time(),))
        c.execute("insert into sessions values(?,?,?)", (sha(tok), user_id, time.time() + SESSION_S))
    return tok


def user_of(req: Request) -> dict | None:
    tok = req.cookies.get("theia")
    if not tok:
        return None
    with db.conn() as c:
        r = c.execute("select u.* from sessions s join users u on u.id=s.user_id where s.hash=? and s.expires_at>?",
                      (sha(tok), time.time())).fetchone()
    return dict(r) if r else None


def need(req: Request, *roles: str) -> dict:
    u = getattr(req.state, "user", None)
    if not u or (roles and u["role"] not in roles):
        raise HTTPException(403, "not allowed")
    return u


def bootstrap() -> None:
    """First start: an admin account and its login link, written to data/admin_login.txt and the log."""
    with db.conn() as c:
        if c.execute("select 1 from users").fetchone():
            return
        uid = c.execute("insert into users(name,role,created) values('admin','admin',?)", (time.time(),)).lastrowid
    url = new_link(uid, 1)
    (home() / "data" / "admin_login.txt").write_text(url + "\n")
    print(f"[theia] first start: admin login link (valid 24 h): {url}", flush=True)


async def middleware(req: Request, call_next):
    path = req.url.path
    req.state.user = user_of(req)
    resp = None
    if not path.startswith(PUBLIC):
        u = req.state.user
        if u is None:
            resp = RedirectResponse("/login") if req.method == "GET" and not path.startswith("/api") \
                else JSONResponse({"detail": "login required"}, 401)
        elif req.method not in ("GET", "HEAD") and not req.headers.get("x-theia"):
            resp = JSONResponse({"detail": "missing X-Theia header"}, 403)
        elif u["role"] == "player" and not (path == "/" or path.startswith(PLAYER_OK)):
            resp = JSONResponse({"detail": "not allowed"}, 403)
    resp = resp or await call_next(req)
    csp = {} if path.endswith("/scoresheet/file") else {  # the browser's pdf viewer needs more than 'self'
        "Content-Security-Policy": "default-src 'self'; img-src 'self' data:; media-src 'self'; "
                                   "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; font-src https://fonts.gstatic.com; "
                                   "script-src 'self' 'unsafe-inline'; frame-ancestors 'none'"}
    resp.headers.update({**csp,
        "X-Content-Type-Options": "nosniff", "X-Frame-Options": "DENY", "Referrer-Policy": "no-referrer",
        "Permissions-Policy": "camera=(), microphone=(), geolocation=()"})
    if path.startswith(("/s/", "/api/s/", "/l/")):
        resp.headers["X-Robots-Tag"] = "noindex, nofollow"
        resp.headers["Cache-Control"] = "no-store"
    if req.headers.get("x-forwarded-proto") == "https":
        resp.headers["Strict-Transport-Security"] = "max-age=31536000"
    return resp


def set_cookie(req: Request, resp: Response, tok: str) -> None:
    resp.set_cookie("theia", tok, max_age=SESSION_S, httponly=True, samesite="lax",
                    secure=req.headers.get("x-forwarded-proto") == "https")


@router.get("/l/{token}")
def redeem(req: Request, token: str):
    limit(req, "login", 10)
    with db.conn() as c:
        r = c.execute("select * from login_links where hash=?", (sha(token),)).fetchone()
        if not r or r["used_at"] or r["expires_at"] < time.time():
            raise HTTPException(410, "this login link is used or expired; ask for a new one")
        c.execute("update login_links set used_at=? where hash=?", (time.time(), sha(token)))
    resp = RedirectResponse("/", status_code=303)
    set_cookie(req, resp, start_session(r["user_id"]))
    return resp


@router.post("/api/logout")
def logout(req: Request):
    tok = req.cookies.get("theia")
    if tok:
        with db.conn() as c:
            c.execute("delete from sessions where hash=?", (sha(tok),))
    resp = JSONResponse({"ok": True})
    resp.delete_cookie("theia")
    return resp


@router.get("/api/me")
def me(req: Request):
    u = need(req)
    return {"id": u["id"], "name": u["name"], "role": u["role"], "player_id": u["player_id"]}


@router.get("/api/users")
def users(req: Request):
    need(req, "admin")
    with db.conn() as c:
        return [dict(r) for r in c.execute(
            "select u.id,u.name,u.role,u.player_id,p.name as player from users u left join players p on p.id=u.player_id order by u.id")]


@router.post("/api/users")
async def add_user(req: Request):
    """{name, role, player_id?} -> the person and a one-time login link to give them."""
    need(req, "admin")
    b = await req.json()
    name, role = str(b.get("name", "")).strip()[:60], b.get("role")
    if not name or role not in ("admin", "coach", "player"):
        raise HTTPException(400, "name and role (admin, coach, player) required")
    with db.conn() as c:
        uid = c.execute("insert into users(name,role,player_id,created) values(?,?,?,?)",
                        (name, role, b.get("player_id"), time.time())).lastrowid
    return {"id": uid, "login_url": new_link(uid)}


@router.post("/api/users/{uid}/link")
def relink(req: Request, uid: int):
    need(req, "admin")
    return {"login_url": new_link(uid)}


@router.delete("/api/users/{uid}")
def del_user(req: Request, uid: int):
    me_ = need(req, "admin")
    if uid == me_["id"]:
        raise HTTPException(400, "cannot remove yourself")
    with db.conn() as c:
        c.execute("delete from sessions where user_id=?", (uid,))
        c.execute("delete from login_links where user_id=?", (uid,))
        c.execute("delete from users where id=?", (uid,))
    return {"ok": True}


def passhash(code: str, salt: str) -> str:
    return hashlib.scrypt(code.encode(), salt=bytes.fromhex(salt), n=2 ** 14, r=8, p=1).hex()


def sign(*parts: str) -> str:
    return hmac.new(secret(), "|".join(parts).encode(), "sha256").hexdigest()
