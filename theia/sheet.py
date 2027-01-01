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


def confident(al: list[tuple], run: int = 2) -> set[int]:
    """Indices into the alignment of exact matches inside at least `run` exact matches in a row (consecutive points and
    rallies). One lone match in a badly detected stretch can be chance; a run is less likely to be."""
    out, stretch = set(), []
    for k, (status, i, j) in enumerate([*al, ("", None, None)]):
        follows = status == "match" and stretch and al[stretch[-1]][1:] == (i - 1, j - 1)
        if not follows:
            if len(stretch) >= run:
                out.update(stretch)
            stretch = []
        if status == "match":
            stretch.append(k)
    return out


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


def _match_all(n: int, m: int, g) -> list[tuple[int, int]]:
    """Monotone pairing of every item of the shorter list (n points vs m rallies) with distinct items of the
    longer, maximising the total gain g(i, j). Returns (i, j) pairs."""
    swap = n > m
    a, b = (m, n) if swap else (n, m)
    gain = (lambda x, y: g(y, x)) if swap else g
    f = [[0.0] * (b + 1) for _ in range(a + 1)]
    for x in range(1, a + 1):
        for y in range(1, b + 1):
            f[x][y] = max(f[x][y - 1] if y > x else -1e9, f[x - 1][y - 1] + gain(x - 1, y - 1)) if y >= x else -1e9
    out, x, y = [], a, b
    while x > 0:
        if y > x and f[x][y] == f[x][y - 1]:
            y -= 1
        else:
            out.append((y - 1, x - 1) if swap else (x - 1, y - 1))
            x, y = x - 1, y - 1
    return out[::-1]


def _place(k: int, lo: float, hi: float, cands) -> list[float]:
    """Start times for k rallies somewhere in [lo, hi]: the likeliest serve candidates, at least 8 s apart, else even spacing."""
    import numpy as np

    c = [(t, p) for t, p in cands if lo + 2 <= t <= hi - 2]
    if len(c) >= k:
        best = {}
        def go(i, left, last):  # choose `left` more candidates after index i, maximising the sum of log P(serve)
            if left == 0:
                return 0.0, []
            if (i, left) in best:
                return best[(i, left)]
            res = (-1e9, [])
            for j in range(i, len(c)):
                if c[j][0] - last < 8 and last > -1e8:
                    continue
                v, rest = go(j + 1, left - 1, c[j][0])
                v += float(np.log(max(c[j][1], 1e-4)))
                if v > res[0]:
                    res = (v, [c[j][0]] + rest)
            best[(i, left)] = res
            return res
        v, pick = go(0, k, -1e9)
        if len(pick) == k:
            return pick
    return [lo + (hi - lo) * (q + 1) / (k + 1) for q in range(k)]


def apply_sheet(mid: str) -> dict:
    """The scoresheet is the truth. Between the rallies that already match it exactly, every sheet point gets exactly one
    rally: the analysis's rallies in that stretch are paired with the sheet's points in order (server and winner are then
    set from the sheet), surplus rallies are ignored, and points the analysis never found are added at the likeliest serve
    time in the stretch (marked for a look, since the time is an estimate). Hand fixes are kept; earlier sheet fixes are redone."""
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
        fixes.drop_source(sid, "sheet")
        R = pd.read_csv(rp)  # detection as it came out
        rs = [{"start_s": x.start_s, "end_s": x.end_s, "serving_team": x.serving_team,
               "winner": x.winner if isinstance(x.winner, str) else "x", "n": int(x.rally), "touches": int(x.touches)} for x in R.itertuples()]
        pts, first = d["points"], d.get("first", "A")
        srv = serving(pts, first)
        al = align_timed(pts, first, rs)
        up = rp.parent.parent.parent / "work" / "web" / sid / "uncertainty.csv"
        cands = []
        if up.exists():
            U = pd.read_csv(up)
            if "p_serve" in U:
                fps = json.loads((up.parent / "meta.json").read_text())["fps"]
                cands = sorted(zip((U.frame / fps).tolist(), U.p_serve.tolist()))
        pairs, ignored, added, notes = [], [], [], []
        seg_I, seg_J, anchor_end = [], [], 0.0
        def close(next_start):
            nonlocal seg_I, seg_J
            if seg_I or seg_J:
                g = lambda i, j: (srv[seg_I[i]] == rs[seg_J[j]]["serving_team"]) + (pts[seg_I[i]] == rs[seg_J[j]]["winner"]) + 0.05 * min(rs[seg_J[j]]["touches"], 6)
                pr = _match_all(len(seg_I), len(seg_J), g) if seg_I and seg_J else []
                pairs.extend((seg_I[i], seg_J[j]) for i, j in pr)
                used_i, used_j = {i for i, _ in pr}, {j for _, j in pr}
                ignored.extend(seg_J[j] for j in range(len(seg_J)) if j not in used_j)
                miss = [seg_I[i] for i in range(len(seg_I)) if i not in used_i]
                # missing points go between the paired rallies around them
                lo = anchor_end
                if miss:
                    hi = next_start
                    times = _place(len(miss), lo, hi, cands)
                    for i, t in zip(miss, times):
                        added.append({"point": i, "start_s": round(t, 2), "end_s": round(min(t + 3.0, hi - 1.0), 2) if hi - t > 4 else round(t + 2.0, 2)})
            seg_I, seg_J = [], []
        for st, i, j in al:
            if st == "match":
                close(rs[j]["start_s"])
                pairs.append((i, j))
                anchor_end = rs[j]["end_s"]
            else:
                if i is not None:
                    seg_I.append(i)
                if j is not None:
                    seg_J.append(j)
        close(max(r["end_s"] for r in rs) + 30.0)
        exact = 0
        for i, j in pairs:
            if srv[i] == rs[j]["serving_team"] and pts[i] == rs[j]["winner"]:
                exact += 1
            else:
                fixes.save(sid, rs[j]["start_s"], {"serving_team": srv[i], "winner": pts[i], "source": "sheet"})
        for j in ignored:
            fixes.save(sid, rs[j]["start_s"], {"ignore": True, "source": "sheet"})
        fixes.set_adds(sid, [{"start_s": a["start_s"], "end_s": a["end_s"], "serving_team": srv[a["point"]], "winner": pts[a["point"]]} for a in added])
        lines = [f"# {web.set_label(sid)}: analysis against the scoresheet\n",
                 f"{len(pts)} sheet points ({d['score_A']}-{d['score_B']}), {len(rs)} rallies detected: {exact} matched exactly, "
                 f"{len(pairs) - exact} set from the sheet, {len(ignored)} ignored as not on the sheet, {len(added)} added from the sheet.\n"]
        lines += [f"- ignored: rally {rs[j]['n']} at {mm(rs[j]['start_s'])} ({rs[j]['touches']} touches)" for j in ignored]
        lines += [f"- added: point {a['point'] + 1} ({srv[a['point']]} served, {pts[a['point']]} won) at about {mm(a['start_s'])}: check the time" for a in added]
        (home() / "output" / "web" / f"review_{sid}.md").write_text("\n".join(lines) + "\n")
        out[sid] = {"matched": exact, "fixed": len(pairs) - exact, "ignored": len(ignored), "added": len(added), "points": len(pts), "rallies": len(rs)}
    return out


@router.post("/api/matches/{mid}/scoresheet/fix")
def fix_from_sheet(req: Request, mid: str):
    need(req, "admin", "coach")
    return apply_sheet(mid)
