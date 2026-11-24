"""Players across matches: name <-> shirt number per match (from the scoresheet roster), career stats from the
per-number analysis, a player's hypest clips, and the signed-in player's own view (/api/me/...)."""
from __future__ import annotations

import re

import pandas as pd
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse

from . import db
from .auth import need
from .paths import home

router = APIRouter()


def sync_roster(mid: str, roster: dict) -> None:
    """Names on the sheet become players (same name = same player); the number is only valid for this match."""
    with db.conn() as c:
        c.execute("delete from roster where match=?", (mid,))
        for t in "AB":
            for e in roster.get(t, []):
                pid = None
                if e["name"]:
                    c.execute("insert or ignore into players(name) values(?)", (e["name"],))
                    pid = c.execute("select id from players where name=?", (e["name"],)).fetchone()["id"]
                c.execute("insert into roster values(?,?,?,?,?)", (mid, t, e["number"], pid, e["name"]))


def roster_of(mid: str, team: str = "A") -> dict[int, str]:
    with db.conn() as c:
        return {r["number"]: r["name"] for r in c.execute("select number,name from roster where match=? and team=?", (mid, team))}


def entries(pid: int) -> list[dict]:
    with db.conn() as c:
        return [dict(r) for r in c.execute("select match,team,number from roster where player_id=?", (pid,))]


def stats_of(pid: int) -> dict:
    """Per match and in total: the analysis row of the player's shirt number (near team only, see who.py)."""
    from . import web

    per, tot = [], {"touches": 0, "aces": 0, "kills": 0, "serves": 0, "attacks": 0, "receptions": 0, "errors": 0}
    titles = web.game().load().get("matches", {})
    for e in entries(pid):
        d = web.match_players(e["match"]).get("numbers", {}).get(e["number"]) if e["team"] == "A" else None
        row = {"match": e["match"], "title": web.match_name(e["match"]) or titles.get(e["match"], {}).get("title"),
               "number": e["number"], "stats": d}
        per.append(row)
        if d:
            tot["touches"] += d["touches"]
            tot["aces"] += d["aces"]
            tot["kills"] += d["kills"]
            tot["serves"] += d["actions"].get("serve", 0)
            tot["attacks"] += d["actions"].get("attack", 0)
            tot["receptions"] += d["actions"].get("reception", 0)
            tot["errors"] += sum(d["errors"].values())
    return {"matches": per, "total": tot}


def clips_of(pid: int, limit: int = 12) -> list[dict]:
    """The match highlight clips (already in hype order) whose rally the player touched the ball in."""
    from . import web
    from .who import vote

    out_dir, res = home() / "output" / web.GAME_ID, []
    for e in entries(pid):
        if e["team"] != "A":
            continue
        mid, num = e["match"], e["number"]
        parts = {sid: pd.read_csv(out_dir / f"{sid}_ball_players.csv") for sid in web.match_sets(mid)
                 if (out_dir / f"{sid}_ball_players.csv").exists()}
        if not parts or num not in vote(pd.concat(parts.values())):
            continue
        rallies = {r["n"]: r for r in web.match_rallies(mid)}
        for c in web.read_csv(out_dir / f"{mid}_clips" / "clips.csv"):
            r = rallies.get(int(c["match_rally"]))
            p = parts.get(r["set"]) if r else None
            if p is None:
                continue
            mine = p[(p.number == num) & (p.time_s >= r["start_s"] - 0.5) & (p.time_s <= r["end_s"] + 0.5)]
            if len(mine):
                res.append({"match": mid, "file": c["file"], "rally": int(c["match_rally"]), "actions": sorted(set(mine.action))})
    return res[:limit]


@router.get("/api/players")
def players(req: Request):
    need(req, "admin", "coach")
    with db.conn() as c:
        return [{**dict(r), "numbers": [dict(x) for x in c.execute("select match,number from roster where player_id=? and team='A'", (r["id"],))]}
                for r in c.execute("select * from players order by name")]


@router.post("/api/players")
async def add(req: Request):
    need(req, "admin", "coach")
    name = str((await req.json()).get("name", "")).strip()[:60]
    if not name:
        raise HTTPException(400, "name required")
    with db.conn() as c:
        c.execute("insert or ignore into players(name) values(?)", (name,))
        return dict(c.execute("select * from players where name=?", (name,)).fetchone())


@router.get("/api/players/{pid}")
def one(req: Request, pid: int):
    need(req, "admin", "coach")
    with db.conn() as c:
        p = c.execute("select * from players where id=?", (pid,)).fetchone()
    if not p:
        raise HTTPException(404)
    return {"player": dict(p), **stats_of(pid), "clips": clips_of(pid)}


def my_player(req: Request) -> int:
    pid = need(req)["player_id"]
    if not pid:
        raise HTTPException(404, "your account is not linked to a player yet")
    return pid


@router.get("/api/me/results")
def my_results(req: Request):
    pid = my_player(req)
    with db.conn() as c:
        name = c.execute("select name from players where id=?", (pid,)).fetchone()["name"]
    return {"name": name, **stats_of(pid), "clips": clips_of(pid)}


@router.get("/api/me/clip/{mid}/{name}")
def my_clip(req: Request, mid: str, name: str):
    if not any(c["match"] == mid and c["file"] == name for c in clips_of(my_player(req), 100)):
        raise HTTPException(404)
    return FileResponse(home() / "output" / "web" / f"{mid}_clips" / name, media_type="video/mp4")
