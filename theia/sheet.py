"""Scoresheet of a match: the photo, the confirmed data (rosters, set scores, point-by-point winners) and the
per-rally comparison with what the video analysis counted. OCR only drafts; a person confirms in the form."""
from __future__ import annotations

import difflib
import json
import re
import time

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse

from . import db
from .auth import need
from .paths import home

router = APIRouter()
EXT = {".png", ".jpg", ".jpeg", ".webp", ".pdf"}
MAX_BYTES = 25 * 2 ** 20
TIME_S = 120.0  # seconds of clock error that cost as much as one wrong letter; points are quicker in some phases, so loose


def get(mid: str) -> dict | None:
    with db.conn() as c:
        r = c.execute("select * from scoresheets where match=?", (mid,)).fetchone()
    return {"file": r["file"], "data": json.loads(r["data"] or "null"), "updated": r["updated"]} if r else None


def clean(data: dict) -> tuple[dict, list[str]]:
    """Validate the form input; returns the normalised data and warnings (e.g. points that do not add up)."""
    out, warn = {"roster": {"A": [], "B": []}, "sets": [],
                 "libero": {t: [int(n) for n in (data.get("libero") or {}).get(t, [])] for t in "AB"}}, []
    for t in "AB":
        seen = set()
        for e in (data.get("roster") or {}).get(t, []):
            n, name = int(e["number"]), str(e.get("name", "")).strip()[:60]
            if not 0 <= n <= 99 or n in seen:
                raise HTTPException(400, f"team {t}: number {n} invalid or twice")
            seen.add(n)
            out["roster"][t].append({"number": n, "name": name})
    for i, s in enumerate(data.get("sets") or [], 1):
        pts = re.sub(r"[^AB]", "", str(s.get("points", "")).upper())
        a, b = s.get("score_A"), s.get("score_B")
        a = int(a) if a not in (None, "") else (pts.count("A") if pts else None)
        b = int(b) if b not in (None, "") else (pts.count("B") if pts else None)
        if pts and (a, b) != (pts.count("A"), pts.count("B")):
            warn.append(f"set {i}: the point sequence has {pts.count('A')}-{pts.count('B')}, the score says {a}-{b}")
        out["sets"].append({"score_A": a, "score_B": b, "points": pts, "first": "B" if s.get("first") == "B" else "A",
                           "lineup": {t: [int(n) for n in (s.get("lineup") or {}).get(t, [])] for t in "AB"}})
    return out, warn


def sets_of(mid: str) -> list[str]:
    from . import web

    return web.match_sets(mid)


def align(sheet: str, seen: str) -> list[tuple[str, int | None, int | None]]:
    """Match two point sequences (letters A/B, x = rally with no winner): (status, sheet index, rally index)
    with status match / mismatch / missing (on the sheet, not found) / extra (found, not on the sheet).
    Aligned by sequence, so one missed rally does not shift all later ones."""
    out = []
    for op, a0, a1, b0, b1 in difflib.SequenceMatcher(None, sheet, seen, autojunk=False).get_opcodes():
        if op == "equal":
            out += [("match", a0 + k, b0 + k) for k in range(a1 - a0)]
        else:
            k = min(a1 - a0, b1 - b0)
            out += [("mismatch", a0 + j, b0 + j) for j in range(k)]
            out += [("missing", a0 + j, None) for j in range(k, a1 - a0)]
            out += [("extra", None, b0 + j) for j in range(k, b1 - b0)]
    return out


def serving(points: str, first: str = "A") -> str:
    """Serving team of each point: the first server, then whoever won the previous point."""
    return (first + points)[: len(points)]


def align_timed(points: str, first: str, rallies: list[dict]) -> list[tuple[str, int | None, int | None]]:
    """Like align, but on (server, winner) per rally and with the clock: the video is one continuous set, so
    sheet point i happens at about the same share of the video as rally j. Without that, runs of equal
    letters match by chance far from where they really are. Returns (status, point index, rally index)."""
    n, m = len(points), len(rallies)
    if not n or not m:
        return [("missing", i, None) for i in range(n)] + [("extra", None, j) for j in range(m)]
    srv = serving(points, first)
    t0, t1 = rallies[0]["start_s"], rallies[-1]["start_s"]
    when = lambda i: t0 + (i - 1) * (t1 - t0) / max(1, n - 2)  # first rally = 2nd point (the 1st may be before the clip), last = last
    def gain(i, j):
        r = rallies[j]
        return (srv[i] == r["serving_team"]) + 1.5 * (points[i] == r["winner"]) + 0.5 - abs(when(i) - r["start_s"]) / TIME_S
    best = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            best[i][j] = max(best[i + 1][j], best[i][j + 1], best[i + 1][j + 1] + gain(i, j))
    out, i, j = [], 0, 0
    while i < n and j < m:
        if best[i][j] == best[i + 1][j + 1] + gain(i, j) and gain(i, j) > 0:
            ok = srv[i] == rallies[j]["serving_team"] and points[i] == rallies[j]["winner"]
            out.append(("match" if ok else "mismatch", i, j))
            i, j = i + 1, j + 1
        elif best[i][j] == best[i + 1][j]:
            out.append(("missing", i, None))
            i += 1
        else:
            out.append(("extra", None, j))
            j += 1
    return out + [("missing", k, None) for k in range(i, n)] + [("extra", None, k) for k in range(j, m)]


def confident(al: list[tuple]) -> set[int]:
    """Indices into the alignment of exact matches that sit next to another exact match (consecutive points and
    rallies). One lone match in a badly detected stretch can be chance; a run of two or more is not."""
    ok = lambda k, di: 0 <= k + di < len(al) and al[k + di][0] == "match" and al[k + di][1] == al[k][1] + di and al[k + di][2] == al[k][2] + di
    return {k for k, a in enumerate(al) if a[0] == "match" and (ok(k, -1) or ok(k, 1))}


def compare(mid: str, rallies: list[dict]) -> dict:
    """Per video: sheet points vs counted rallies. {sets: [...summary], rallies: {match rally n: status}}"""
    sh = get(mid)
    if not sh or not sh["data"]:
        return {"sets": [], "rallies": {}}
    res, status = [], {}
    for k, sid in enumerate(sets_of(mid)):
        if k >= len(sh["data"]["sets"]) or not sh["data"]["sets"][k]["points"]:
            continue
        pts = sh["data"]["sets"][k]["points"]
        rs = [r for r in rallies if r["set"] == sid and not r.get("ignore")]
        first = sh["data"]["sets"][k].get("first", "A")
        al = align_timed(pts, first, rs)
        srv, run = serving(pts, first), {"A": 0, "B": 0}
        score = []
        for ch in pts:
            run[ch] += 1
            score.append((run["A"], run["B"]))
        for st, i, j in al:
            if j is not None:
                status[rs[j]["n"]] = {"status": st} if i is None else {
                    "status": st, "point": i + 1, "serve": srv[i], "win": pts[i], "score": score[i]}
        cnt = lambda s: sum(1 for x in al if x[0] == s)
        look = []  # for the review list: sheet points without a rally (with the video window to look in) and rallies not on the sheet
        for q, (st, i, j) in enumerate(al):
            if st == "missing":
                prev = next((al[z][2] for z in range(q - 1, -1, -1) if al[z][2] is not None), None)
                nxt = next((al[z][2] for z in range(q + 1, len(al)) if al[z][2] is not None), None)
                look.append({"kind": "missing", "point": i + 1, "score": score[i], "serve": srv[i], "win": pts[i],
                             "from_s": rs[prev]["end_s"] if prev is not None else 0.0, "to_s": rs[nxt]["start_s"] if nxt is not None else None})
            elif st == "extra":
                look.append({"kind": "extra", "rally": rs[j]["n"], "from_s": rs[j]["start_s"], "to_s": rs[j]["end_s"]})
            elif st == "mismatch":
                look.append({"kind": "mismatch", "rally": rs[j]["n"], "point": i + 1, "serve": srv[i], "win": pts[i],
                             "from_s": rs[j]["start_s"], "to_s": rs[j]["end_s"]})
        res.append({"set": sid, "look": look, "sheet_points": len(pts), "rallies": len(rs), "match": cnt("match"),
                    "mismatch": cnt("mismatch"), "missing": cnt("missing"), "extra": cnt("extra"),
                    "agree": round(cnt("match") / max(1, len(pts)), 2)})
    return {"sets": res, "rallies": status}


@router.put("/api/matches/{mid}/scoresheet")
async def upload(req: Request, mid: str, name: str):
    need(req, "admin", "coach")
    from . import web

    suffix = "." + name.rsplit(".", 1)[-1].lower() if "." in name else ""
    if mid not in web.game().load().get("matches", {}) or suffix not in EXT:
        raise HTTPException(400, "unknown match or file type (png, jpg, webp, pdf)")
    d = home() / "data" / "scoresheets" / mid
    d.mkdir(parents=True, exist_ok=True)
    dst, n = d / f"sheet{suffix}", 0
    with open(dst, "wb") as f:
        async for chunk in req.stream():
            n += len(chunk)
            if n > MAX_BYTES:
                dst.unlink()
                raise HTTPException(413, "file over 25 MB")
            f.write(chunk)
    with db.conn() as c:
        c.execute("insert into scoresheets(match,file,updated) values(?,?,?) on conflict(match) do update set file=excluded.file,updated=excluded.updated",
                  (mid, dst.name, time.time()))
    return {"file": dst.name}


@router.get("/api/matches/{mid}/scoresheet")
def show(req: Request, mid: str):
    from . import web

    need(req, "admin", "coach")
    return {**(get(mid) or {"file": None, "data": None}), "compare": compare(mid, web.match_rallies(mid)),
            "sets": [web.set_label(s) for s in sets_of(mid)]}


@router.get("/api/matches/{mid}/scoresheet/file")
def file(req: Request, mid: str):
    need(req, "admin", "coach")
    sh = get(mid)
    p = home() / "data" / "scoresheets" / mid / (sh or {}).get("file", "-")
    if not re.fullmatch(r"[\w.-]+", mid) or not p.exists():
        raise HTTPException(404)
    return FileResponse(p, content_disposition_type="inline")


@router.post("/api/matches/{mid}/scoresheet/ocr")
def ocr(req: Request, mid: str):
    """Draft: the text lines easyocr finds on the photo, to copy from into the form. Images only."""
    need(req, "admin", "coach")
    sh = get(mid)
    p = home() / "data" / "scoresheets" / mid / (sh or {}).get("file", "-")
    if not p.exists() or p.suffix == ".pdf":
        raise HTTPException(400, "upload an image (png/jpg) to read it; pdf is not supported")
    import easyocr

    reader = easyocr.Reader(["en"], gpu=False, model_storage_directory=str(home() / "models" / "easyocr"))
    return {"lines": [t for _, t, c in reader.readtext(str(p)) if c > 0.2]}


def apply(mid: str, raw: dict) -> list[str]:
    """Store confirmed sheet data: rosters feed the player database, set scores set the winners."""
    from . import players, web

    data, warn = clean(raw)
    with db.conn() as c:
        c.execute("update scoresheets set data=?,updated=? where match=?", (json.dumps(data), time.time(), mid))
    players.sync_roster(mid, data["roster"])
    for sid, s in zip(sets_of(mid), data["sets"]):
        if s["score_A"] is not None and s["score_B"] is not None and s["score_A"] != s["score_B"]:
            web.set_winner(sid, "A" if s["score_A"] > s["score_B"] else "B")
    return warn


@router.put("/api/matches/{mid}/scoresheet/data")
async def save(req: Request, mid: str):
    """Confirmed sheet: rosters (names feed the player database), set scores (set the winners), point order."""
    need(req, "admin", "coach")
    if not get(mid):
        raise HTTPException(400, "upload the scoresheet first")
    raw = await req.json()
    old = (get(mid) or {}).get("data") or {"sets": []}
    raw.setdefault("libero", old.get("libero"))
    for i, st in enumerate(raw.get("sets") or []):  # the form does not show these: keep what was read from the pdf
        if "points" not in st and i < len(old["sets"]):
            st.update({k: old["sets"][i].get(k) for k in ("points", "first", "lineup") if old["sets"][i].get(k) is not None})
    return {"ok": True, "warnings": apply(mid, raw)}


@router.post("/api/matches/{mid}/scoresheet/read")
def read_digital(req: Request, mid: str):
    """A SAMS Score PDF has real text: read rosters, set scores and the exact point order from it, no OCR."""
    from .sams import parse

    need(req, "admin", "coach")
    sh = get(mid)
    p = home() / "data" / "scoresheets" / mid / (sh or {}).get("file", "-")
    if not p.exists() or p.suffix != ".pdf":
        raise HTTPException(400, "upload the SAMS Score pdf first")
    try:
        d = parse(p)
    except ValueError as e:
        raise HTTPException(422, str(e))
    warn = apply(mid, d)
    return {"ok": True, "teams": d["teams"], "date": d["date"], "warnings": warn, "fixed": apply_sheet(mid)}


def sheet_winners(mid: str, k: int, rallies: list[dict]) -> list[str | None]:
    """For the rallies of the k-th video of a match: the winner the scoresheet gives the aligned point
    (None where a rally matches no point, or there is no sheet for that video)."""
    sh = get(mid)
    if not sh or not sh["data"] or k >= len(sh["data"]["sets"]) or not sh["data"]["sets"][k]["points"]:
        return [None] * len(rallies)
    s = sh["data"]["sets"][k]
    out, al = [None] * len(rallies), align_timed(s["points"], s.get("first", "A"), rallies)
    for q in confident(al):  # only runs of exact matches: a lone match can be chance and would put a lost rally in a reel
        out[al[q][2]] = s["points"][al[q][1]]
    return out


def apply_sheet(mid: str) -> dict:
    """The scoresheet is the truth: where the analysis has a rally in the right place (next to rallies that match
    exactly) but the wrong server or winner, set the sheet's values as a fix. Everything else (points the analysis
    never found, rallies not on the sheet, mismatches in badly detected stretches) is only listed, in
    output/web/review_<set>.md, for a person to look at. Returns per set what was fixed and listed."""
    import pandas as pd

    from . import fixes, web

    sh = get(mid)
    if not sh or not sh["data"]:
        raise HTTPException(400, "no scoresheet data")
    out, mm = {}, lambda t: f"{int(t // 60)}:{int(t % 60):02d}"
    for k, sid in enumerate(sets_of(mid)):
        d = sh["data"]["sets"][k] if k < len(sh["data"]["sets"]) else None
        rp = home() / "output" / "web" / f"{sid}_ball_rallies.csv"
        if not d or not d["points"] or not rp.exists():
            continue
        R = pd.read_csv(rp)  # detection as it came out, not with earlier fixes
        rs = [{"start_s": x.start_s, "end_s": x.end_s, "serving_team": x.serving_team,
               "winner": x.winner if isinstance(x.winner, str) else "x", "n": int(x.rally), "touches": int(x.touches)} for x in R.itertuples()]
        al = align_timed(d["points"], d.get("first", "A"), rs)
        srv, fixed, later = serving(d["points"], d.get("first", "A")), 0, []
        near_match = lambda q, di: 0 <= q + di < len(al) and al[q + di][0] == "match" and al[q + di][1] == al[q][1] + di and al[q + di][2] == al[q][2] + di
        for q, (st, i, j) in enumerate(al):
            if st == "mismatch" and (near_match(q, -1) or near_match(q, 1)):
                fixes.save(sid, rs[j]["start_s"], {"serving_team": srv[i], "winner": d["points"][i], "source": "sheet"})
                fixed += 1
            elif st != "match":
                later.append((st, i, j))
        lines = [f"# {web.set_label(sid)}: analysis against the scoresheet\n", f"{len(d['points'])} sheet points ({d['score_A']}-{d['score_B']}), {len(rs)} rallies detected. "
                 f"{sum(1 for a in al if a[0] == 'match')} match exactly, {fixed} fixed from the sheet, {len(later)} left for a person.\n"]
        for st, i, j in later:
            if st == "missing":
                lines.append(f"- point {i + 1} ({srv[i]} served, {d['points'][i]} won): no rally detected")
            elif st == "extra":
                lines.append(f"- rally {rs[j]['n']} at {mm(rs[j]['start_s'])} ({rs[j]['touches']} touches): not on the sheet")
            else:
                lines.append(f"- rally {rs[j]['n']} at {mm(rs[j]['start_s'])}: analysis says serve {rs[j]['serving_team']} won {rs[j]['winner']}, point {i + 1} says serve {srv[i]} won {d['points'][i]}")
        (home() / "output" / "web" / f"review_{sid}.md").write_text("\n".join(lines) + "\n")
        out[sid] = {"fixed": fixed, "left": len(later), "points": len(d["points"]), "rallies": len(rs)}
    return out


@router.post("/api/matches/{mid}/scoresheet/fix")
def fix_from_sheet(req: Request, mid: str):
    need(req, "admin", "coach")
    return apply_sheet(mid)
