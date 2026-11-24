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
