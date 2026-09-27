"""Offline player identity: tracker fragments -> roster slots.

The tracker restarts a player under a new ID after every occlusion or exit from the
frame. Because we analyse after the fact, we can link fragments ("tracklets") over the
whole segment instead of frame-to-frame:

1. drop non-players: spectators, bench, referees, line judges (seated / stationary /
   rarely inside the playing area);
2. assign teams: side of the net when a tracklet clearly stays on one side (players never
   cross it), else jersey colour clusters (the libero's different shirt is its own
   cluster, mapped to a team by side);
3. cluster each team's tracklets into slots with average-linkage merging on appearance +
   colour + motion plausibility, under hard constraints: tracklets visible at the same
   time are never the same player, a confident jersey number forces a merge, and at most
   `max_slots_per_team` slots survive;
4. at most `max_players_per_team` slots are shown per frame.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .court import LENGTH, NET_X, WIDTH
from .settings import Settings

COLOR_SCALE = 25.0  # Lab distance that counts as "clearly different kit"


@dataclass
class Appearance:
    frame: np.ndarray
    track_id: np.ndarray
    emb: np.ndarray  # (n, d) L2-normalised
    color: np.ndarray  # (n, 3) Lab

    @classmethod
    def load(cls, path: str | Path) -> "Appearance | None":
        path = Path(path)
        if not path.exists():
            return None
        z = np.load(path)
        return cls(z["frame"], z["track_id"], z["emb"].astype(np.float32), z["color"])


def split_at_net(df: pd.DataFrame, fps: float, min_s: float = 0.3) -> pd.DataFrame:
    """Players never cross the net, so a track that does is the tracker swapping two people.
    Give each same-side stretch (ignoring flickers shorter than min_s) its own track id."""
    df = df.sort_values(["track_id", "frame"])
    side = (df.cx.to_numpy() >= NET_X).astype(int)
    tid = df.track_id.to_numpy()
    frame = df.frame.to_numpy()
    new = tid.astype(np.int64) * 1000  # sub-track ids: original*1000 + piece
    piece, cur, run_start = 0, None, 0
    for i in range(len(df)):
        if i == 0 or tid[i] != tid[i - 1]:
            piece, cur, run_start = 0, side[i], i
        elif side[i] != cur:
            # does the other side persist for min_s? then it's a real switch
            j = i
            while j < len(df) and tid[j] == tid[i] and side[j] != cur:
                j += 1
            if (frame[j - 1] - frame[i]) / fps >= min_s:
                piece += 1
                cur = side[i]
        new[i] = tid[i] * 1000 + piece
    return df.assign(raw_track_id=tid, track_id=new)


def _intervals(frames: np.ndarray, max_gap: int) -> list[tuple[int, int]]:
    """Frames where a track was actually seen, as [start, end] runs (gaps <= max_gap bridged)."""
    frames = np.sort(frames)
    cut = np.flatnonzero(np.diff(frames) > max_gap)
    starts = np.concatenate([[frames[0]], frames[cut + 1]])
    ends = np.concatenate([frames[cut], [frames[-1]]])
    return list(zip(starts.tolist(), ends.tolist()))


def _overlap(a: list[tuple[int, int]], b: list[tuple[int, int]]) -> int:
    """Frames two interval lists have in common."""
    i = j = total = 0
    while i < len(a) and j < len(b):
        lo, hi = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if lo <= hi:
            total += hi - lo + 1
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return total


def tracklet_table(df: pd.DataFrame, app: Appearance | None, fps: float, s: Settings) -> pd.DataFrame:
    """One row per raw track: time span, where it is, how it moves, what it looks like."""
    df = df.sort_values("frame")
    g = df.groupby("track_id")
    head, tail = g.head(3).groupby("track_id"), g.tail(3).groupby("track_id")
    h, w = df.y2 - df.y1, df.x2 - df.x1
    inplay = df.cx.between(-3.5, LENGTH + 3.5) & df.cy.between(-1.0, WIDTH + 1.0)
    t = pd.DataFrame({
        "f0": g.frame.min(), "f1": g.frame.max(), "n": g.size(),
        "x0": head.cx.mean(), "y0": head.cy.mean(), "x1": tail.cx.mean(), "y1": tail.cy.mean(),
        "mx": g.cx.median(), "my": g.cy.median(),
        "spread": np.hypot(g.cx.std().fillna(0), g.cy.std().fillna(0)),
        "inplay": inplay.groupby(df.track_id).mean(),
        "seated": (h / w.clip(lower=1) < s.seated_aspect).groupby(df.track_id).mean(),
        "side_a": (df.cx < NET_X).groupby(df.track_id).mean(),
    })
    t["span_s"] = (t.f1 - t.f0 + 1) / fps
    t["ivals"] = df.groupby("track_id").frame.agg(lambda f: _intervals(f.to_numpy(), int(0.5 * fps)))
    t["incourt"] = (df.cx.between(0, LENGTH) & df.cy.between(0, WIDTH)).groupby(df.track_id).mean()
    embs: dict[int, np.ndarray] = {}
    colors: dict[int, np.ndarray] = {}
    if app is not None and len(app.frame):
        for tid, idx in pd.Series(np.arange(len(app.track_id))).groupby(app.track_id):
            if tid in t.index:
                e = app.emb[idx.to_numpy()].mean(axis=0)
                embs[tid] = e / (np.linalg.norm(e) + 1e-9)
                colors[tid] = np.nanmedian(app.color[idx.to_numpy()], axis=0)
    t["emb"] = pd.Series([embs.get(i) for i in t.index], index=t.index, dtype=object)
    t["color"] = pd.Series([colors.get(i) for i in t.index], index=t.index, dtype=object)
    return t


def classify_people(t: pd.DataFrame, s: Settings) -> pd.Series:
    """'player' or why not."""
    on_court = t.mx.between(0, LENGTH) & t.my.between(0, WIDTH)
    reason = pd.Series("player", index=t.index)
    reason[t.span_s < s.min_tracklet_s] = "too short"
    reason[(reason == "player") & (t.inplay < s.spectator_inplay_frac)] = "outside play area"
    service_zone = (~t.mx.between(0, LENGTH)) & t.mx.between(-4, LENGTH + 4) & t.my.between(-0.5, WIDTH + 0.5)
    reason[(reason == "player") & (t.incourt < s.player_incourt_frac) & ~service_zone] = "rarely on court (bench / coach)"
    reason[(reason == "player") & (t.seated > 0.5) & ~on_court] = "seated off court"
    reason[(reason == "player") & (t.spread < s.stationary_std_m) & ~on_court & (t.span_s > 3)] = "stationary off court"
    return reason


def assign_teams(t: pd.DataFrame, s: Settings) -> pd.Series:
    """Side of the net. Tracks are split at net crossings first, so each piece is one side;
    shirt colour proved too lighting-dependent to overrule it."""
    return pd.Series(np.where(t.side_a >= 0.5, "A", "B"), index=t.index)


def _pair_distances(t: pd.DataFrame, fps: float, s: Settings, motion_only: bool = False
                    ) -> tuple[np.ndarray, np.ndarray]:
    """Tracklet distance matrix and the 'visible at the same time' matrix.

    motion_only: only short gaps with a physically plausible jump are linkable, nearest
    continuation first (the reliable evidence); otherwise appearance + colour + a motion
    penalty (for linking over long gaps, e.g. a player leaving the frame)."""
    n = len(t)
    f0, f1 = t.f0.to_numpy(), t.f1.to_numpy()
    overlap = (f0[:, None] <= f1[None, :]) & (f0[None, :] <= f1[:, None])
    np.fill_diagonal(overlap, False)

    gap = (f0[None, :] - f1[:, None]) / fps  # gap[i, j] > 0 when i ends before j starts
    jump = np.hypot(t.x1.to_numpy()[:, None] - t.x0.to_numpy()[None, :],
                    t.y1.to_numpy()[:, None] - t.y0.to_numpy()[None, :])
    allowed = 1.0 + s.stitch_speed_mps * np.clip(gap, 0, None)
    if motion_only:
        g = np.where(gap > 0, gap, gap.T)
        rel = np.where(gap > 0, jump / allowed, (jump / allowed).T)
        d = np.where((g > 0) & (g <= s.stitch_max_gap_s) & (rel <= 1), rel * s.id_link_threshold, np.inf)
        np.fill_diagonal(d, np.inf)
        return d, overlap

    d = np.zeros((n, n))
    have_emb = t.emb.map(lambda e: e is not None).to_numpy()
    if have_emb.any():
        E = np.stack([e if e is not None else np.zeros_like(t.emb[have_emb].iloc[0]) for e in t.emb])
        app = 1 - E @ E.T
        app[~have_emb, :] = 0.5  # unknown appearance: neutral
        app[:, ~have_emb] = 0.5
        d += s.id_w_appearance * app
        C = np.stack([c if c is not None else np.full(3, np.nan) for c in t.color])
        cd = np.linalg.norm(C[:, None] - C[None, :], axis=2) / COLOR_SCALE
        d += s.id_w_color * np.nan_to_num(np.minimum(cd, 2.0), nan=0.5)
    pen = np.clip((jump - allowed) / 5.0, 0, 1)
    d += s.id_w_motion * np.where(gap > 0, pen, pen.T)  # symmetric: whichever order is chronological
    np.fill_diagonal(d, np.inf)
    return d, overlap


def _agglomerate(D: np.ndarray, O: np.ndarray, num: np.ndarray, threshold: float, single: bool) -> np.ndarray:
    """Greedy agglomerative merging under cannot-link (O: co-visible) and number constraints.
    Mutates D, O and num to cluster level; returns the root label of every item."""
    n = len(D)
    size = np.ones(n)
    alive = np.ones(n, dtype=bool)
    label = np.arange(n)

    def merge(i: int, j: int) -> None:  # j into i
        with np.errstate(invalid="ignore"):
            if single:
                D[i, :] = np.minimum(D[i, :], D[j, :])
            else:  # Lance-Williams update for average linkage
                D[i, :] = (size[i] * D[i, :] + size[j] * D[j, :]) / (size[i] + size[j])
        D[:, i] = D[i, :]
        D[i, i] = np.inf
        O[i, :] |= O[j, :]
        O[:, i] = O[i, :]
        size[i] += size[j]
        alive[j] = False
        D[j, :] = D[:, j] = np.inf
        label[label == j] = i
        if np.isnan(num[i]):
            num[i] = num[j]

    # must-link: same confident number, never co-visible
    for val in pd.unique(num[~np.isnan(num)]):
        members = [i for i in range(n) if alive[i] and num[i] == val]
        for j in members[1:]:
            if alive[members[0]] and not O[members[0], j]:
                merge(members[0], j)

    while True:
        M = np.where(O | ~alive[None, :] | ~alive[:, None], np.inf, D)
        # different confident numbers are different players
        M[~np.isnan(num[:, None]) & ~np.isnan(num[None, :]) & (num[:, None] != num[None, :])] = np.inf
        i, j = divmod(int(np.argmin(M)), n)
        if not np.isfinite(M[i, j]) or M[i, j] > threshold:
            break
        merge(i, j)
    return label


def _chain_table(t: pd.DataFrame, chain: pd.Series) -> pd.DataFrame:
    """Collapse motion chains into one row each (same columns the distance functions use)."""
    t = t.assign(chain=chain)
    first = t.sort_values("f0").groupby("chain").head(1).set_index("chain")
    last = t.sort_values("f1").groupby("chain").tail(1).set_index("chain")
    g = t.groupby("chain")
    ct = pd.DataFrame({"f0": g.f0.min(), "f1": g.f1.max(), "n": g.n.sum(),
                       "x0": first.x0, "y0": first.y0, "x1": last.x1, "y1": last.y1})

    def mean_emb(rows):
        es = [(e, w) for e, w in zip(rows.emb, rows.n) if e is not None]
        if not es:
            return None
        e = sum(w * e for e, w in es)
        return e / (np.linalg.norm(e) + 1e-9)

    def med_color(rows):
        cs = [c for c in rows.color if c is not None]
        return np.nanmedian(np.stack(cs), axis=0) if cs else None

    ct["ivals"] = pd.Series({k: sorted(iv for ivs in r.ivals for iv in ivs) for k, r in g}, dtype=object)
    ct["emb"] = pd.Series({k: mean_emb(r) for k, r in g}, dtype=object)
    ct["color"] = pd.Series({k: med_color(r) for k, r in g}, dtype=object)
    return ct


def _assign_lanes(ct: pd.DataFrame, cnum: np.ndarray, fps: float, s: Settings) -> np.ndarray:
    """Pack motion chains into `max_players_per_team` lanes (a team has 6 on court).

    Longest chains are placed first (most reliable), each into the lane where it fits best:
    no time overlap with the lane's chains (hard), smooth motion to the lane's chains just
    before / after it, similar appearance and shirt colour, agreeing jersey number.
    Chains that fit no lane (a 7th simultaneous person: coach, substitute at the line) are
    noise (-1)."""
    n_lanes = s.max_players_per_team
    lanes: list[list[int]] = [[] for _ in range(n_lanes)]
    lane_num: list[float] = [np.nan] * n_lanes
    f0, f1 = ct.f0.to_numpy(), ct.f1.to_numpy()
    x0, y0, x1, y1 = (ct[c].to_numpy() for c in ("x0", "y0", "x1", "y1"))
    emb = ct.emb.to_list()
    col = ct.color.to_list()
    out = np.full(len(ct), -1)

    def motion(a: int, b: int) -> float:  # chain a ends before chain b starts
        gap = (f0[b] - f1[a]) / fps
        if gap > s.smooth_max_gap_s:
            return 0.5  # long absence (left the frame / hidden): position says little
        rel = np.hypot(x1[a] - x0[b], y1[a] - y0[b]) / (1.0 + s.stitch_speed_mps * gap)
        return rel if rel <= 1.5 else np.inf  # a teleport means a different person

    ivals = ct.ivals.to_list()
    tol = int(0.5 * fps)  # tracker hand-overs and duplicate boxes overlap briefly

    def cost(c: int, lane: list[int], k: int) -> float:
        if sum(_overlap(ivals[c], ivals[m]) for m in lane if f0[c] <= f1[m] and f0[m] <= f1[c]) > tol:
            return np.inf
        cst = 0.0
        before = [m for m in lane if f1[m] < f0[c]]
        after = [m for m in lane if f0[m] > f1[c]]
        cst += motion(max(before, key=lambda m: f1[m]), c) if before else 0.5
        cst += motion(c, min(after, key=lambda m: f0[m])) if after else 0.5
        if emb[c] is not None:
            es = [emb[m] for m in lane if emb[m] is not None]
            if es:
                mean = np.mean(es, axis=0)
                cst += s.id_w_appearance * (1 - float(emb[c] @ mean / (np.linalg.norm(mean) + 1e-9)))
        if col[c] is not None:
            cs = [col[m] for m in lane if col[m] is not None]
            if cs:
                cst += s.id_w_color * min(float(np.linalg.norm(col[c] - np.median(cs, axis=0))) / COLOR_SCALE, 2.0)
        if not np.isnan(cnum[c]) and not np.isnan(lane_num[k]):
            cst += -1.0 if cnum[c] == lane_num[k] else 5.0
        return cst

    for c in np.argsort(-(f1 - f0)):
        costs = [cost(c, lane, k) for k, lane in enumerate(lanes)]
        k = int(np.argmin(costs))
        if np.isfinite(costs[k]):
            lanes[k].append(c)
            out[c] = k
            if np.isnan(lane_num[k]) and not np.isnan(cnum[c]):
                lane_num[k] = cnum[c]
    return out


def cluster_slots(t: pd.DataFrame, numbers: pd.Series, fps: float, s: Settings) -> pd.Series:
    """One team's tracklets -> slot label per tracklet (-1 = noise).

    1. chain fragments by motion (short gaps, plausible jump; single linkage) - reliable;
    2. pack chains into 6 lanes (players on court), longest first, by motion continuity,
       appearance, colour and jersey number - never two chains in a lane at the same time."""
    if len(t) == 0:
        return pd.Series(dtype=int)
    num = numbers.reindex(t.index).to_numpy(dtype=float, copy=True)
    Dm, Om = _pair_distances(t, fps, s, motion_only=True)
    chain = pd.Series(_agglomerate(Dm, Om, num.copy(), s.id_link_threshold, single=True), index=t.index)
    ct = _chain_table(t, chain)
    cnum = pd.Series(num, index=t.index).groupby(chain).agg(
        lambda v: v.dropna().mode().iloc[0] if v.notna().any() else np.nan).reindex(ct.index).to_numpy(dtype=float)
    lane = pd.Series(_assign_lanes(ct, cnum, fps, s), index=ct.index)
    return chain.map(lane)


def vote_numbers(ocr: pd.DataFrame, key: pd.Series, s: Settings) -> pd.Series:
    """Confident jersey number per group (key maps track_id -> group)."""
    out = pd.Series(np.nan, index=pd.unique(key), dtype=float)
    if ocr is None or ocr.empty:
        return out
    o = ocr[ocr.track_id.isin(key.index)].assign(g=lambda d: d.track_id.map(key))
    for g, reads in o.groupby("g"):
        votes = reads.groupby("number").conf.agg(["sum", "size"])
        best = votes["sum"].idxmax()
        if votes.loc[best, "size"] >= s.ocr_min_votes and votes.loc[best, "sum"] / votes["sum"].sum() >= s.ocr_min_share:
            out[g] = best
    return out


def load_roster(path: str | Path) -> dict[str, str]:
    """roster.json: {"A-P3": 7, "B-P1": "Libero", ...}; empty/null entries are ignored."""
    path = Path(path)
    if not path.exists():
        return {}
    return {k: str(v) for k, v in json.loads(path.read_text()).items() if v not in (None, "")}


def resolve_identities(df: pd.DataFrame, app: Appearance | None, ocr: pd.DataFrame, fps: float,
                       s: Settings, roster: dict[str, str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """df: detections with cx, cy. Returns (player rows with team/slot/number/player_id,
    tracklet table with the decision for every raw track)."""
    df = split_at_net(df, fps)
    key = df[["frame", "raw_track_id", "track_id"]]
    if app is not None and len(app.frame):  # appearance / OCR were recorded against the raw tracker ids
        m = pd.DataFrame({"frame": app.frame, "raw_track_id": app.track_id}).merge(key, how="left")
        ok = m.track_id.notna().to_numpy()
        app = Appearance(app.frame[ok], m.track_id[ok].to_numpy(np.int64), app.emb[ok], app.color[ok])
    if ocr is not None and not ocr.empty:
        ocr = ocr.rename(columns={"track_id": "raw_track_id"}).merge(key, how="inner")
    t = tracklet_table(df, app, fps, s)
    t["status"] = classify_people(t, s)
    t["team"] = assign_teams(t, s)
    t["slot"] = ""
    track_numbers = vote_numbers(ocr, pd.Series(t.index, index=t.index), s)

    for team in ("A", "B"):
        sub = t[(t.status == "player") & (t.team == team)]
        lab = cluster_slots(sub, track_numbers, fps, s)
        # stable slot names by first appearance
        order = sub.assign(lab=lab)[lab >= 0].groupby("lab").f0.min().sort_values()
        names = {l: f"{team}-P{i + 1}" for i, l in enumerate(order.index)}
        t.loc[sub.index, "slot"] = lab.map(names).fillna("")
        t.loc[sub.index[lab.to_numpy() < 0], "status"] = "extra person (team already has 6)"

    t["number"] = np.nan
    slotted = t[t.slot != ""]
    slot_numbers = vote_numbers(ocr, slotted.slot, s)
    # one number per team: the slot with the most support keeps it
    for (team, num), grp in slotted.assign(num=slotted.slot.map(slot_numbers)).dropna(subset=["num"]).groupby(["team", "num"]):
        winners = grp.groupby("slot").n.sum().sort_values(ascending=False)
        slot_numbers[winners.index[1:]] = np.nan
    t.loc[slotted.index, "number"] = slotted.slot.map(slot_numbers)

    roster = roster or {}
    def pid(row) -> str:
        if row.slot in roster:
            return f"{row.team}#{roster[row.slot]}"
        return f"{row.team}#{int(row.number)}" if pd.notna(row.number) else row.slot
    t["player_id"] = [pid(r) if r.slot else "" for r in t.itertuples()]

    rows = df[df.track_id.isin(t.index[t.slot != ""])].join(t[["team", "slot", "number", "player_id"]], on="track_id")
    rows = _cap_per_frame(rows, t, s)
    return rows, t


def _cap_per_frame(rows: pd.DataFrame, t: pd.DataFrame, s: Settings) -> pd.DataFrame:
    """A team never has more than 6 on court: in crowded frames drop the least established slots.
    Also a slot is one person: if two of its rows share a frame keep the larger box."""
    rows = rows.assign(_h=rows.y2 - rows.y1).sort_values("_h", ascending=False).drop_duplicates(["frame", "slot"])
    life = t[t.slot != ""].assign(life=lambda d: d.f1 - d.f0 + 1).groupby("slot").life.sum()
    rows = rows.assign(_life=rows.slot.map(life)).sort_values(["frame", "team", "_life"], ascending=[True, True, False])
    rank = rows.groupby(["frame", "team"]).cumcount()
    return rows[rank < s.max_players_per_team].drop(columns=["_h", "_life"]).sort_values(["frame", "slot"])
