"""Compare detected rallies with a hand-labelled ground truth.

Ground truth: a CSV with at least time_s, team, true_event rows for each rally's 'serve'
(team = serving team) and its end ('end' / 'point', team = winner). Times may contain
text ('~82.3'); the first number is used.
"""
from __future__ import annotations

import pandas as pd


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.extract(r"(\d+(?:\.\d+)?)")[0], errors="coerce")


def truth_rallies(gt: pd.DataFrame) -> pd.DataFrame:
    gt = gt.assign(t=_num(gt.time_s), ev=gt.true_event.astype(str).str.lower()).dropna(subset=["t"]).sort_values("t")
    serves = gt[gt.ev == "serve"]
    ends = gt[gt.ev.isin(["end", "point"])]
    rows = []
    for s in serves.itertuples():
        e = ends[ends.t > s.t]
        if e.empty:
            continue
        e = e.iloc[0]
        rows.append({"start": s.t, "end": e.t, "serving": s.team, "winner": e.team})
    return pd.DataFrame(rows)


def score_rallies(truth: pd.DataFrame, detected: pd.DataFrame, pad: float = 1.5) -> dict:
    """detected: rallies.csv (start_s, end_s, serving_team, winner)."""
    d = detected.assign(mid=(detected.start_s + detected.end_s) / 2)
    frag, serve_ok, win_ok, matched = [], 0, 0, set()
    for t in truth.itertuples():
        hit = d[(d.end_s >= t.start - pad) & (d.start_s <= t.end + pad)]
        frag.append(len(hit))
        matched |= set(hit.index)
        if len(hit):
            serve_ok += hit.iloc[0].serving_team == t.serving
            win_ok += hit.iloc[-1].winner == t.winner
    phantom = len(d) - len(matched)
    n = len(truth)
    true_score = truth.winner.value_counts().to_dict()
    det_score = detected.winner.value_counts().to_dict()
    return {
        "true rallies": n, "detected rallies": len(d),
        "found": sum(f > 0 for f in frag), "split (extra pieces)": sum(max(0, f - 1) for f in frag),
        "phantom (outside any rally)": phantom,
        "serving team right": f"{serve_ok}/{n}", "winner right": f"{win_ok}/{n}",
        "true points": f"A{true_score.get('A', 0)}-B{true_score.get('B', 0)}",
        "detected points": f"A{det_score.get('A', 0)}-B{det_score.get('B', 0)}",
    }
