"""Digital scoresheet from SAMS Score (the league's PDF, text not a photo): rosters, set results and the exact
point order of every set, read from the text positions. Layout is fixed by the template (A4 landscape).

Point order: a serving turn is recorded by the score its team had when the turn ended (cell numbers in the
serve-rotation grid). A team's points between two turn ends are won in one run, so with the first server known
(the team without the X in its first cell) turns alternate A, B, A, ... and each adds (end - previous score) points."""
from __future__ import annotations

import re

ROW_H, COL_W = 114, 330  # pt between set rows / columns in the template


def _rows(words, tol=2.5):
    rows = []
    for w in sorted(words, key=lambda w: (w[1], w[0])):
        if rows and abs(rows[-1][0] - w[1]) <= tol:
            rows[-1][1].append(w)
        else:
            rows.append([w[1], [w]])
    return [sorted(r, key=lambda w: w[0]) for _, r in rows]


def _name(tokens: list[str]) -> str:
    s = " ".join(tokens)
    return " ".join(reversed([x.strip() for x in s.split(",", 1)])) if "," in s else s


def roster(words, x0: float, x1: float) -> list[dict]:
    """Players of one team panel (up to its 'Libero' heading): [{number, name}]."""
    lib = min((w[1] for w in words if w[4] == "Libero" and x0 <= w[0] < x1), default=999)
    out = []
    for r in _rows([w for w in words if x0 <= w[0] < x1 and 306 < w[1] < lib - 1]):
        t = [w[4] for w in r]
        if re.fullmatch(r"\d{1,2}", t[0]):
            name = [x for x in t[1:] if x not in ("X", "XH", "H", "E", "C", "N")]
            out.append({"number": int(t[0]), "name": _name(name)})
    return out


def turns(words, x0: float, x1: float, y0: float) -> tuple[list[int], bool]:
    """(end scores of the team's serving turns in order, True if the team has the X = receives first)."""
    cells = [w for w in words if x0 <= w[0] < x1 and y0 + 68 <= w[1] <= y0 + 92]
    x = any(w[4] in ("╳", "X") for w in cells)
    return sorted(int(w[4]) for w in cells if re.fullmatch(r"\d{1,2}", w[4])), x


POS = ("I", "II", "III", "IV", "V", "VI")


def lineup(words, x0: float, x1: float, y0: float) -> list[int]:
    """Shirt numbers of the starting six, serve-order positions I..VI (empty if not found)."""
    hw = [w for w in words if w[4] in POS and x0 <= w[0] < x1 and y0 + 10 <= w[1] <= y0 + 30]
    heads = sorted((w[0], w[4]) for w in hw)
    hy = hw[0][1] if hw else 0
    nums = [w for w in words if re.fullmatch(r"\d{1,2}", w[4]) and x0 <= w[0] < x1 and hy + 5 < w[1] <= hy + 17]
    if len(heads) != 6:
        return []
    out = {}
    for w in nums:
        k = min(range(6), key=lambda i: abs(heads[i][0] + 5 - w[0]))
        out.setdefault(heads[k][1], int(w[4]))
    return [out[p] for p in POS] if len(out) == 6 else []


def liberos(words, x0: float, x1: float) -> list[int]:
    """Numbers listed under the 'Libero' heading of a team panel."""
    ys = [w[1] for w in words if w[4] == "Libero" and x0 <= w[0] < x1]
    end = min([w[1] for w in words if w[4] == "Offizielle" and x0 <= w[0] < x1] or [999])
    if not ys:
        return []
    return [int(r[0][4]) for r in _rows([w for w in words if x0 <= w[0] < x1 and ys[0] + 3 < w[1] < end - 1]) if re.fullmatch(r"\d{1,2}", r[0][4])]


def order(a_ends: list[int], b_ends: list[int], a_first: bool) -> str:
    """Winner of every rally as letters, from the turn end scores of both teams."""
    ends, prev, seq, turn = {"A": a_ends, "B": b_ends}, {"A": 0, "B": 0}, "", "A" if a_first else "B"
    idx = {"A": 0, "B": 0}
    while idx["A"] < len(a_ends) or idx["B"] < len(b_ends):
        if idx[turn] >= len(ends[turn]):
            break
        e = ends[turn][idx[turn]]
        idx[turn] += 1
        seq += turn * max(0, e - prev[turn])
        prev[turn] = max(prev[turn], e)
        turn = "B" if turn == "A" else "A"
    return seq


def parse(path) -> dict:
    """{teams: {A, B}, date, roster: {A, B}, sets: [{score_A, score_B, points}]} (A = home column of the sheet's (A)); raises ValueError."""
    import pymupdf

    p = pymupdf.open(str(path))[0]
    words = p.get_text("words")
    text = p.get_text()
    m = re.search(r"Männer B\s+(.+?)\s+vs\.\s+(.+?)\s+A\s+Spiel", text.replace("\n", " "))
    if not m or "Aufschlag" not in text:
        raise ValueError("not a SAMS Score sheet")
    res = {"teams": {"A": m.group(2).strip(), "B": m.group(1).strip()}, "date": (re.search(r"(\d\d)\.(\d\d)\.(\d{4})", text) or [None])[0],
           "roster": {"B": roster(words, 575, 705), "A": roster(words, 705, 830)}, "sets": [],
           "libero": {"B": liberos(words, 588, 705), "A": liberos(words, 705, 830)}}
    ez = next(w for w in words if w[4] == "Ergebnisse")
    final = {}
    for r in _rows([w for w in words if abs(w[0] - ez[0]) < 90 and ez[3] < w[1] < ez[3] + 100]):
        t = [w[4] for w in r]
        if len(t) == 10 and all(x.isdigit() for x in t) and 1 <= int(t[4]) <= 5:
            final[int(t[4])] = (int(t[6]), int(t[3]))  # (A points, B points)
    for k in range(1, 6):
        if k not in final:
            continue
        row = 70 + ROW_H * ((k - 1) // 2)
        halves = [(135, row), (441, row)] if k == 5 else [(135 + COL_W * ((k - 1) % 2), row)]  # set 5: sides switch at 8, a second block
        ends, a_first = {"A": [], "B": []}, True
        first_left = None
        for h, (x0, y0) in enumerate(halves):
            left = [w[4] for w in words if y0 + 1 < w[1] < y0 + 9 and x0 + 30 <= w[0] < x0 + 120 and w[4] in ("A", "B")]
            left = left[0] if left else "A"
            right = "B" if left == "A" else "A"
            first_left = first_left or left
            (tl, xl), (tr, xr) = turns(words, x0 - 18, x0 + 118, y0), turns(words, x0 + 140, x0 + 270, y0) if h == 0 else ([], False)
            ends[left] += tl
            ends[right] += tr
            if h == 0:
                a_first = not (xl if left == "A" else xr)  # the team without the X serves first
        ends = {t: sorted(v) for t, v in ends.items()}
        x0, y0 = halves[0]
        l, r = lineup(words, x0 - 18, x0 + 118, y0), lineup(words, x0 + 140, x0 + 270, y0)
        start = {first_left: l, ("B" if first_left == "A" else "A"): r}
        pts = order(ends["A"], ends["B"], a_first)
        res["sets"].append({"score_A": final[k][0], "score_B": final[k][1], "points": pts, "first": "A" if a_first else "B", "lineup": start})
    if not res["sets"]:
        raise ValueError("no set results found")
    return res
