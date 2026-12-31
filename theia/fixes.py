"""Manual corrections of detected rallies (who served, who won, 'not a rally'), kept next to the labels in
input/web/<set>_rally_fixes.json and keyed by the rally's start, so a re-run of the analysis keeps them: a fix
goes to the nearest rally within TOL, one fix per rally, and one that matches nothing or two is reported, never dropped.
Keys are "12.34" ("12.34a": made on a rally added from the scoresheet); older files have whole seconds ("12").
Every consumer (rally list, score, clips, reels, scoresheet comparison) reads rallies through apply()."""
from __future__ import annotations

import json
import sys

import pandas as pd

from .paths import home

TOL = 1.5  # s. Above the start shifts seen between reruns, under half the usual gap between rallies
MARGIN = 0.5  # s. A nearest rally (or fix) must beat the next one by this much: the rounding of old keys
ADDED = "added from the scoresheet"
_told: set[str] = set()


def _path(sid: str):
    return home() / "input" / "web" / f"{sid}_rally_fixes.json"


def load(sid: str) -> dict:
    p = _path(sid)
    return json.loads(p.read_text()) if p.exists() else {}


def _adds(sid: str):
    return home() / "input" / "web" / f"{sid}_rally_adds.json"


def adds(sid: str) -> list[dict]:
    """Rallies the scoresheet says happened but the analysis never found: [{start_s, end_s, serving_team, winner}]."""
    return json.loads(_adds(sid).read_text()) if _adds(sid).exists() else []


def set_adds(sid: str, rows: list[dict]) -> None:
    _adds(sid).parent.mkdir(parents=True, exist_ok=True)
    _adds(sid).write_text(json.dumps(rows, indent=1))


def drop_source(sid: str, source: str) -> None:
    """Forget the fixes one source (the scoresheet) made, keeping the ones people made by hand."""
    f = {k: v for k, v in load(sid).items() if v.get("source") != source}
    _path(sid).parent.mkdir(parents=True, exist_ok=True)
    _path(sid).write_text(json.dumps(f, indent=1))


def key(start_s: float, added: bool = False) -> str:
    return f"{float(start_s):.2f}" + ("a" if added else "")


def match(f: dict, rallies: list[tuple[float, bool]]) -> tuple[dict[int, str], dict[str, str]]:
    """rallies: (start_s, added from the scoresheet). Returns {rally position: fix key} and {unused fix key: why}."""
    claims: dict[int, list] = {}
    unused = {}
    for k, x in f.items():
        t, own_add, old = float(k.rstrip("a")), k.endswith("a"), "." not in k

        def near(added):
            return sorted((abs(s - t), i) for i, (s, a) in enumerate(rallies) if a == added and abs(s - t) <= TOL)

        c = near(own_add) or (near(False) if own_add else [])
        if not c and old and x.get("source") != "sheet":  # an old hand fix may belong to an added rally
            c = [(d, i) for d, i in near(True) if round(rallies[i][0]) == int(k)]
        if not c:
            unused[k] = f"no rally starts within {TOL} s"
        elif len(c) > 1 and c[1][0] - c[0][0] < MARGIN:
            unused[k] = "two rallies are about equally close"
        else:
            claims.setdefault(c[0][1], []).append((c[0][0], k))
    got = {}
    for i, c in claims.items():
        c.sort()
        if len(c) > 1 and c[1][0] - c[0][0] < MARGIN:
            unused.update({k: "several fixes fit the same rally" for d, k in c if d - c[0][0] < MARGIN})
            unused.update({k: "another fix is closer to the rally" for d, k in c if d - c[0][0] >= MARGIN})
        else:
            got[i] = c[0][1]
            unused.update({k: "another fix is closer to the rally" for _, k in c[1:]})
    return got, unused


def _rallies(sid: str) -> list[tuple[float, bool]]:
    p = home() / "output" / "web" / f"{sid}_ball_rallies.csv"
    found = pd.read_csv(p).start_s if p.exists() else []
    return [(float(s), False) for s in found] + [(float(a["start_s"]), True) for a in adds(sid)]


def _report(sid: str, f: dict, unused: dict) -> list[dict]:
    out = []
    for k, why in sorted(unused.items(), key=lambda u: float(u[0].rstrip("a"))):
        t, x = float(k.rstrip("a")), f[k]
        out.append({"time_s": t, "why": why, "fix": x})
        what = ", ".join(f"{n} {x[n]}" for n in ("serving_team", "winner", "ignore", "reviewed") if n in x)
        line = (f"[{sid}] rally fix at {int(t // 60)}:{int(t % 60):02d} ({what}; {x.get('source', 'by hand')}) NOT applied: "
                f"{why}. It stays in {_path(sid).name}.")
        if line not in _told:  # the web server applies on every request
            _told.add(line)
            print(line, file=sys.stderr)
    return out


def save(sid: str, start_s: float, patch: dict | None, added: bool = False) -> None:
    """patch: any of winner (A/B/None), serving_team (A/B), ignore (bool); None clears all fixes of the rally.
    The rally's fix is found the way apply() finds it and moves to the rally's present start."""
    f = load(sid)
    rallies = _rallies(sid)
    i = next((i for i, (s, a) in enumerate(rallies) if a == added and abs(s - start_s) < 0.01), None)
    if i is None:
        i = len(rallies)
        rallies.append((float(start_s), added))
    k = match(f, rallies)[0].get(i)
    if patch is None:
        f.pop(k, None)
    elif patch.get("source") == "sheet" and k and f[k].get("source") != "sheet":
        return  # hand fixes are kept
    else:
        cur = f.pop(k, {})
        cur.update({k: v for k, v in patch.items() if k in ("winner", "serving_team", "ignore", "source", "reviewed")})
        if "source" not in patch and {"winner", "serving_team", "ignore"} & patch.keys():
            cur.pop("source", None)  # now a hand fix: redoing the scoresheet must not drop it
        f[key(start_s, added)] = cur
    _path(sid).parent.mkdir(parents=True, exist_ok=True)
    _path(sid).write_text(json.dumps(f, indent=1))


def apply(sid: str, R: pd.DataFrame, sheet: bool = True) -> pd.DataFrame:
    """Rallies with the fixes applied, plus `fixed` and `ignore` columns; running score recomputed without ignored ones.
    Fixes that could not be applied are printed and listed in attrs["unmatched"]. Without `sheet`, only what people
    corrected: nothing the scoresheet set or added."""
    R, f = R.copy(), load(sid)
    if not sheet:
        f = {k: v for k, v in f.items() if v.get("source") != "sheet"}
    extra = adds(sid) if sheet else []
    if extra:  # rallies the sheet has and the video analysis missed
        add = pd.DataFrame([{"rally": 0, "start_s": a["start_s"], "end_s": a["end_s"], "serving_team": a["serving_team"],
                             "server": a["serving_team"], "touches": 0, "sequence": ADDED,
                             "end": "scoresheet", "winner": a["winner"], "result": ""} for a in extra])
        R = pd.concat([R, add], ignore_index=True).sort_values("start_s", ignore_index=True)
        R["rally"] = range(1, len(R) + 1)
    R["added"] = R["sequence"].eq(ADDED) if "sequence" in R else False
    R["fixed"], R["ignore"], R["reviewed"] = False, False, False
    got, unused = match(f, [(float(s), bool(a)) for s, a in zip(R.start_s, R.added)])
    for pos, i in enumerate(R.index):
        x = f.get(got.get(pos))
        if x:
            R.loc[i, "fixed"] = True
            R.loc[i, "ignore"] = bool(x.get("ignore"))
            R.loc[i, "reviewed"] = bool(x.get("reviewed")) or x.get("source") != "sheet"  # any hand edit counts; the sheet's own fixes do not
            for k in ("winner", "serving_team"):
                if k in x:
                    R.loc[i, k] = x[k]
    live = R[~R.ignore]
    R["score_A"] = (live.winner == "A").cumsum().reindex(R.index).ffill().fillna(0).astype(int)
    R["score_B"] = (live.winner == "B").cumsum().reindex(R.index).ffill().fillna(0).astype(int)
    R.attrs["unmatched"] = _report(sid, f, unused)
    return R


def _rej(mid: str):
    return home() / "input" / "web" / f"{mid}_highlight_rejects.json"


def rejected(mid: str) -> list[dict]:
    """Highlight moments a person rejected (not the near team's attack): [{set, time_s}]."""
    return json.loads(_rej(mid).read_text()) if _rej(mid).exists() else []


def reject(mid: str, sid: str, time_s: float) -> None:
    r = rejected(mid)
    if not any(x["set"] == sid and abs(x["time_s"] - time_s) < 0.5 for x in r):
        r.append({"set": sid, "time_s": round(float(time_s), 2)})
        _rej(mid).write_text(json.dumps(r, indent=1))


def _nums(sid: str):
    return home() / "input" / "web" / f"{sid}_number_fixes.json"


def numbers(sid: str) -> dict:
    """Shirt numbers set by hand: {touch frame: {number (None = unknown), action, time_s}}."""
    return json.loads(_nums(sid).read_text()) if _nums(sid).exists() else {}


def save_number(sid: str, frame: int, entry: dict | None) -> None:
    """None removes the hand-set number near this frame, giving the automatic read back."""
    f = {k: v for k, v in numbers(sid).items() if abs(int(k) - frame) > 3}
    if entry is not None:
        f[str(int(frame))] = entry
    _nums(sid).parent.mkdir(parents=True, exist_ok=True)
    _nums(sid).write_text(json.dumps(f, indent=1))
