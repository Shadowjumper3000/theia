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
    """The match highlight clips (already in hype order) in which the player is in contact with the ball at the
    highlighted moment (attack, block, dig or serve), checked against the ball's position at the touch."""
    from . import web
    from .who import player_touches, vote

    out_dir, res = home() / "output" / web.GAME_ID, []
    for e in entries(pid):
        if e["team"] != "A":
            continue
        mid, num = e["match"], e["number"]
        parts = {sid: pd.read_csv(out_dir / f"{sid}_ball_players.csv") for sid in web.match_sets(mid)
                 if (out_dir / f"{sid}_ball_players.csv").exists() and (out_dir / f"{sid}_ball_touches.csv").exists()}
        if not parts or num not in vote(pd.concat(parts.values())):
            continue
        mine = {sid: player_touches(p, pd.read_csv(out_dir / f"{sid}_ball_touches.csv"), num) for sid, p in parts.items()}
        for c in web.read_csv(out_dir / f"{mid}_clips" / "clips.csv"):
            m = mine.get(c["set"])
            if m is None:
                continue
            near = m[(m.time_s - float(c["peak_s"])).abs() <= 0.8]
            if len(near):
                res.append({"match": mid, "file": c["file"], "rally": int(c["match_rally"]), "actions": sorted(set(near.action))})
    return res[:limit]


POS = {"I": "back right", "II": "front right", "III": "front middle", "IV": "front left", "V": "back left", "VI": "back middle"}


def team_and_position(pid: int) -> dict:
    """Team name (most common over the player's matches) and the position the player most often starts in,
    from the scoresheet's starting line-ups (serve-order I-VI), 'Libero', or 'Substitute' if never in the starting six.
    Rotation during a set is not tracked: this is the start position only."""
    from collections import Counter

    from . import web
    from .sheet import get

    teams, pos = Counter(), Counter()
    for e in entries(pid):
        sets = web.match_sets(e["match"])
        names = web.team_names(sets[0]) if sets else {"A": "Team A", "B": "Team B"}
        teams[names[e["team"]]] += 1
        d = (get(e["match"]) or {}).get("data") or {}
        if e["number"] in (d.get("libero") or {}).get(e["team"], []):
            pos["Libero"] += 1
        for st in d.get("sets", []):
            lu = (st.get("lineup") or {}).get(e["team"], [])
            if e["number"] in lu:
                pos[["I", "II", "III", "IV", "V", "VI"][lu.index(e["number"])]] += 1
    top = pos.most_common(1)
    code = top[0][0] if top else "Substitute"
    return {"team": teams.most_common(1)[0][0] if teams else "No team", "position": code,
            "position_label": f"{POS[code]} ({code})" if code in POS else code, "position_sets": top[0][1] if top else 0}


@router.get("/api/players")
def players(req: Request):
    need(req, "admin", "coach")
    with db.conn() as c:
        rows = [dict(r) for r in c.execute("select * from players order by name")]
        for r in rows:
            r["numbers"] = [dict(x) for x in c.execute("select match,number from roster where player_id=? and team='A'", (r["id"],))]
    return [{**r, **team_and_position(r["id"]), "reel": (home() / "output" / "web" / f"player_{r['id']}_reel.mp4").exists()} for r in rows]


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
    return {"player": dict(p), **team_and_position(pid), **stats_of(pid), "clips": clips_of(pid),
            "reel": (home() / "output" / "web" / f"player_{pid}_reel.mp4").exists()}


@router.get("/api/players/{pid}/reel")
def reel_file(req: Request, pid: int):
    need(req, "admin", "coach")
    p = home() / "output" / "web" / f"player_{pid}_reel.mp4"
    if not p.exists():
        raise HTTPException(404)
    return FileResponse(p, media_type="video/mp4")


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
