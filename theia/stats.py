"""Aggregate rallies into a per-player box score and a rally log."""
from __future__ import annotations

import pandas as pd

from .events import Rally

ACTION_COLS = {"serve": "serves", "reception": "receptions", "set": "sets",
               "attack": "attacks", "block": "block_touches", "dig": "digs"}
CREDIT_COLS = ["aces", "service_errors", "reception_errors", "kills", "attack_errors",
               "block_points", "dig_errors", "errors", "unclear"]
CREDIT_MAP = {"ace": "aces", "service_error": "service_errors", "reception_error": "reception_errors",
              "kill": "kills", "attack_error": "attack_errors", "block_point": "block_points",
              "dig_error": "dig_errors", "error": "errors", "unclear": "unclear"}
COLUMNS = ["player", "team", "number", "points", "kills", "attacks", "attack_errors", "hit_pct",
           "aces", "serves", "service_errors", "block_points", "block_touches", "digs", "dig_errors",
           "receptions", "reception_errors", "sets", "errors", "total_errors", "unclear"]


def player_stats(rallies: list[Rally]) -> pd.DataFrame:
    rows: dict[str, dict] = {}

    def row(pid: str, team: str) -> dict:
        return rows.setdefault(pid, {"player": pid, "team": team, **{c: 0 for c in list(ACTION_COLS.values()) + CREDIT_COLS}})

    team_of = {}
    for r in rallies:
        for t in r.touches:
            team_of[t.player_id] = t.team
            if t.action in ACTION_COLS:
                row(t.player_id, t.team)[ACTION_COLS[t.action]] += 1
        for pid, stat in r.credits:
            row(pid, team_of[pid])[CREDIT_MAP[stat]] += 1

    df = pd.DataFrame(list(rows.values()), columns=["player", "team", *ACTION_COLS.values(), *CREDIT_COLS])
    if df.empty:
        return pd.DataFrame(columns=COLUMNS)
    return _finish(df)


def _finish(df: pd.DataFrame) -> pd.DataFrame:
    """Derived columns + team total rows, from the raw per-player counts."""
    df["number"] = df.player.str.extract(r"#(\d+)$")[0].astype("Int64")
    df["points"] = df.kills + df.aces + df.block_points
    df["hit_pct"] = ((df.kills - df.attack_errors) / df.attacks.where(df.attacks > 0)).round(3)
    df["total_errors"] = df.service_errors + df.reception_errors + df.attack_errors + df.dig_errors + df.errors
    df = df.sort_values(["team", "number", "player"], na_position="last")
    totals = df.drop(columns=["player", "number", "hit_pct"]).groupby("team").sum(numeric_only=True).reset_index()
    totals["player"] = "TEAM " + totals.team
    totals["hit_pct"] = ((totals.kills - totals.attack_errors) / totals.attacks.where(totals.attacks > 0)).round(3)
    return pd.concat([df, totals], ignore_index=True)[COLUMNS]


def merge_stats(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Sum box scores of several segments. Side A must be the same team in every segment."""
    raw = ["team", *ACTION_COLS.values(), *CREDIT_COLS]
    df = pd.concat([f[~f.player.str.startswith("TEAM ")] for f in frames], ignore_index=True)
    df = df.reindex(columns=df.columns.union(["unclear"], sort=False)).fillna({"unclear": 0})  # files from before the column
    # track-based ids (A-t12) are per segment; keep them apart
    seg_ids = [f"{p}@{i}" if "#" not in p else p for i, f in enumerate(frames, 1)
               for p in f.player[~f.player.str.startswith("TEAM ")]]
    df["player"] = seg_ids
    df = df.groupby("player", as_index=False)[raw].agg({"team": "first", **{c: "sum" for c in raw[1:]}})
    return _finish(df)


def rally_log(rallies: list[Rally], fps: float) -> pd.DataFrame:
    score = {"A": 0, "B": 0}
    rows = []
    for r in rallies:
        if r.winner:
            score[r.winner] += 1
        rows.append({
            "rally": r.rally_id,
            "start_s": round(r.start_frame / fps, 2),
            "end_s": round(r.end_frame / fps, 2),
            "serving_team": r.serving_team,
            "server": r.touches[0].player_id,
            "touches": len(r.touches),
            "sequence": " > ".join(f"{t.player_id} {t.action}" for t in r.touches),
            "end": r.end_reason,
            "landing_x": None if r.landing_xy is None else round(r.landing_xy[0], 2),
            "landing_y": None if r.landing_xy is None else round(r.landing_xy[1], 2),
            "winner": r.winner,
            "result": r.note,
            "score_A": score["A"],
            "score_B": score["B"],
        })
    return pd.DataFrame(rows)


def touch_log(rallies: list[Rally], fps: float) -> pd.DataFrame:
    return pd.DataFrame([
        {"rally": r.rally_id, "frame": t.frame, "time_s": round(t.frame / fps, 2), "player": t.player_id,
         "team": t.team, "action": t.action, "court_x": round(t.court_xy[0], 2), "court_y": round(t.court_xy[1], 2)}
        for r in rallies for t in r.touches
    ])
