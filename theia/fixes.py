"""Manual corrections of detected rallies (who served, who won, 'not a rally'), kept next to the labels in
input/web/<set>_rally_fixes.json and keyed by the rally's start second, so a re-run of the analysis keeps them.
Every consumer (rally list, score, clips, reels, scoresheet comparison) reads rallies through apply()."""
from __future__ import annotations

import json

import pandas as pd

from .paths import home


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


def key(start_s: float) -> str:
    return str(int(round(float(start_s))))


def save(sid: str, start_s: float, patch: dict | None) -> None:
    """patch: any of winner (A/B/None), serving_team (A/B), ignore (bool); None clears all fixes of the rally."""
    f = load(sid)
    if patch is None:
        f.pop(key(start_s), None)
    else:
        cur = f.setdefault(key(start_s), {})
        cur.update({k: v for k, v in patch.items() if k in ("winner", "serving_team", "ignore", "source", "reviewed")})
    _path(sid).parent.mkdir(parents=True, exist_ok=True)
    _path(sid).write_text(json.dumps(f, indent=1))


def apply(sid: str, R: pd.DataFrame) -> pd.DataFrame:
    """Rallies with the fixes applied, plus `fixed` and `ignore` columns; running score recomputed without ignored ones."""
    R, f = R.copy(), load(sid)
    extra = adds(sid)
    if extra:  # rallies the sheet has and the video analysis missed
        add = pd.DataFrame([{"rally": 0, "start_s": a["start_s"], "end_s": a["end_s"], "serving_team": a["serving_team"],
                             "server": a["serving_team"], "touches": 0, "sequence": "added from the scoresheet",
                             "end": "scoresheet", "winner": a["winner"], "result": ""} for a in extra])
        R = pd.concat([R, add], ignore_index=True).sort_values("start_s", ignore_index=True)
        R["rally"] = range(1, len(R) + 1)
    R["added"] = R["sequence"].eq("added from the scoresheet") if "sequence" in R else False
    R["fixed"], R["ignore"], R["reviewed"] = False, False, False
    for i, r in R.iterrows():
        x = f.get(key(r.start_s))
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
