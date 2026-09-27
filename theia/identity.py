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


def _trusted(df: pd.DataFrame, s: Settings) -> pd.Series:
    """Rows whose court position can be believed: feet visible and inside the playing area
    (a track's first frames and partly hidden players project far off the court)."""
    m = s.play_area_margin_m
    ok = df.cx.between(-m, LENGTH + m) & df.cy.between(-m, WIDTH + m)
    if "hidden_feet" in df:
        ok &= ~df.hidden_feet
    return ok


def split_at_net(df: pd.DataFrame, fps: float, min_s: float = 1.0, band_m: float = 0.5) -> pd.DataFrame:
    """Players never cross the net, so a track that does is the tracker swapping two people.
    A switch counts only when the track stays more than band_m past the net for min_s:
    blockers stand right at the net and far-side depth noise makes their feet flicker
    across it, which must not chop them into pieces."""
    df = df.sort_values(["track_id", "frame"])
    x = df.cx.where(_trusted(df, Settings())).groupby(df.track_id).transform(lambda v: v.ffill().bfill())
    x = x.fillna(df.cx).to_numpy()  # hidden-feet positions are unreliable: carry the last good one
    tid = df.track_id.to_numpy()
    frame = df.frame.to_numpy()
    new = np.empty(len(df), dtype=np.int64)
    i = 0
    while i < len(df):
        j = i
        while j < len(df) and tid[j] == tid[i]:
            j += 1  # rows i..j-1 are one raw track
        piece = 0
        side = 1 if np.median(x[i:min(j, i + 15)]) >= NET_X else 0
        k = i
        while k < j:
            new[k] = tid[k] * 1000 + piece
            beyond = (x[k] < NET_X - band_m) if side else (x[k] > NET_X + band_m)
            if beyond:  # how long does it stay clearly on the other side?
                m = k
                while m < j and ((x[m] < NET_X) if side else (x[m] >= NET_X)):
                    m += 1
                if (frame[m - 1] - frame[k]) / fps >= min_s:
                    piece += 1
                    side = 1 - side
                    new[k] = tid[k] * 1000 + piece
            k += 1
        i = j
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
    """One row per raw track: time span, where it is, how it moves, what it looks like.
    Positions come from rows with visible feet when a track has any."""
    df = df.sort_values("frame")
    good = _trusted(df, s)
    has_good = good.groupby(df.track_id).transform("any")
    pos_rows = df[good | ~has_good]
    g = df.groupby("track_id")
    gp = pos_rows.groupby("track_id")
    head, tail = gp.head(5).groupby("track_id"), gp.tail(5).groupby("track_id")
    h, w = df.y2 - df.y1, df.x2 - df.x1
    inplay = df.cx.between(-3.5, LENGTH + 3.5) & df.cy.between(-1.0, WIDTH + 1.0)
    t = pd.DataFrame({
        "f0": g.frame.min(), "f1": g.frame.max(), "n": g.size(),
        "x0": head.cx.median(), "y0": head.cy.median(), "x1": tail.cx.median(), "y1": tail.cy.median(),
        "mx": gp.cx.median(), "my": gp.cy.median(),
        "spread": np.hypot(gp.cx.std().fillna(0), gp.cy.std().fillna(0)),
        "inplay": inplay.groupby(df.track_id).mean(),
        "seated": (h / w.clip(lower=1) < s.seated_aspect).groupby(df.track_id).mean(),
        "side_a": (pos_rows.cx < NET_X).groupby(pos_rows.track_id).mean(),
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


def find_duplicates(df: pd.DataFrame, min_share: float = 0.6) -> set[int]:
    """Tracks that are a second box on someone already tracked: while both are visible, the
    smaller box sits (mostly) inside the other one. Keeps the track with more detections."""
    together: dict[tuple[int, int], int] = {}
    inside: dict[tuple[int, int], int] = {}
    for _, g in df.groupby("frame"):
        if len(g) < 2:
            continue
        b = g[["x1", "y1", "x2", "y2"]].to_numpy()
        tid = g.track_id.to_numpy()
        area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
        iw = np.clip(np.minimum(b[:, None, 2], b[None, :, 2]) - np.maximum(b[:, None, 0], b[None, :, 0]), 0, None)
        ih = np.clip(np.minimum(b[:, None, 3], b[None, :, 3]) - np.maximum(b[:, None, 1], b[None, :, 1]), 0, None)
        contained = iw * ih / np.maximum(np.minimum(area[:, None], area[None, :]), 1.0)
        ii, jj = np.nonzero(np.triu(contained > 0.8, 1))
        for i, j in zip(ii, jj):
            key = (int(min(tid[i], tid[j])), int(max(tid[i], tid[j])))
            inside[key] = inside.get(key, 0) + 1
    if not inside:
        return set()
    n = df.groupby("track_id").size()
    frames = df.groupby("track_id").frame.agg(["min", "max"])
    dup = set()
    for (a, b), k in inside.items():
        lo, hi = max(frames.loc[a, "min"], frames.loc[b, "min"]), min(frames.loc[a, "max"], frames.loc[b, "max"])
        co = min(len(df.frame[(df.track_id == a) & df.frame.between(lo, hi)]),
                 len(df.frame[(df.track_id == b) & df.frame.between(lo, hi)])) if hi >= lo else 0
        if co and k >= min_share * co:
            dup.add(a if n[a] < n[b] else b)
    return dup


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


def _items(tab: pd.DataFrame, num: np.ndarray, chain: np.ndarray) -> list[dict]:
    cols = ("f0", "f1", "x0", "y0", "x1", "y1", "emb", "color", "ivals", "n")
    return [dict(zip(cols, vals), num=nm, chain=ch)
            for vals, nm, ch in zip(zip(*(tab[c].to_list() for c in cols)), num, chain)]


def _pack(items: list[dict], lanes: list[list[dict]], lane_num: list[float], fps: float, s: Settings) -> np.ndarray:
    """Lane packing in time order. An item goes into the lane where it fits best:
    no time overlap with the lane's items beyond a hand-over tolerance (hard), plausible motion
    to the lane's items just before / after it, similar appearance and shirt colour, agreeing
    jersey number. Returns the lane per item (-1 = fits nowhere)."""
    tol = int(0.5 * fps)  # tracker hand-overs and duplicate boxes overlap briefly

    def motion(a: dict, b: dict) -> float:  # a starts before b
        gap = max(0.0, (b["f0"] - a["f1"]) / fps)  # tolerated hand-over overlaps count as no gap
        if gap > s.smooth_max_gap_s:
            return 0.75  # long absence (left the frame / hidden): possible, but an empty lane is likelier
        # allowance: walking speed times the gap, plus position noise (far-side depth is coarse)
        rel = np.hypot(a["x1"] - b["x0"], a["y1"] - b["y0"]) / (s.handover_noise_m + s.stitch_speed_mps * gap)
        return rel if rel <= 1.0 else np.inf  # a teleport means a different person

    def cost(c: dict, lane: list[dict], k: int) -> float:
        if sum(_overlap(c["ivals"], m["ivals"]) for m in lane if c["f0"] <= m["f1"] and m["f0"] <= c["f1"]) > tol:
            return np.inf
        before = [m for m in lane if m["f0"] < c["f0"]]
        after = [m for m in lane if m["f0"] >= c["f0"]]
        cst = motion(max(before, key=lambda m: m["f1"]), c) if before else 0.5
        cst += motion(c, min(after, key=lambda m: m["f0"])) if after else 0.5
        if c["emb"] is not None:
            es = [m["emb"] for m in lane if m["emb"] is not None]
            if es:
                mean = np.mean(es, axis=0)
                cst += s.id_w_appearance * (1 - float(c["emb"] @ mean / (np.linalg.norm(mean) + 1e-9)))
        if c["color"] is not None:
            cs = [m["color"] for m in lane if m["color"] is not None]
            if cs:
                cst += s.id_w_color * min(float(np.linalg.norm(c["color"] - np.median(cs, axis=0))) / COLOR_SCALE, 2.0)
        if not np.isnan(c["num"]) and not np.isnan(lane_num[k]):
            cst += -1.0 if c["num"] == lane_num[k] else 5.0
        if any(m["chain"] == c["chain"] for m in lane):
            cst -= 1.5  # motion-linked to fragments already in this lane: very likely the same player
        return cst

    out = np.full(len(items), -1)
    idx_of = {id(it): i for i, it in enumerate(items)}
    # time order, like live tracking: each fragment continues the lane that fits it best
    for i in sorted(range(len(items)), key=lambda i: items[i]["f0"]):
        c = items[i]
        costs = [cost(c, lane, k) for k, lane in enumerate(lanes)]
        k = int(np.argmin(costs))
        if not np.isfinite(costs[k]):
            # every lane busy: a solid track may evict clearly weaker fragments in its way
            best = None
            for k2, lane in enumerate(lanes):
                blocking = [m for m in lane if _overlap(c["ivals"], m["ivals"]) > 0]
                if blocking and sum(m["n"] for m in blocking) * 2 < c["n"]:
                    rest = [m for m in lane if m not in blocking]
                    cst = cost(c, rest, k2) + sum(m["n"] for m in blocking) / max(c["n"], 1)
                    if np.isfinite(cst) and (best is None or cst < best[0]):
                        best = (cst, k2, blocking)
            if best is None:
                continue
            _, k, blocking = best
            for m in blocking:
                lanes[k].remove(m)
                out[idx_of[id(m)]] = -1
        lanes[k].append(c)
        out[i] = k
        if np.isnan(lane_num[k]) and not np.isnan(c["num"]):
            lane_num[k] = c["num"]
    return out


def cluster_slots(t: pd.DataFrame, numbers: pd.Series, fps: float, s: Settings) -> pd.Series:
    """One team's tracklets -> slot label per tracklet (-1 = noise).

    1. chain fragments by motion (short gaps, plausible jump; single linkage) - reliable links;
    2. pack the fragments themselves into 6 lanes (a team has 6 on court), most detections
       first, so solid tracks claim lanes before small pieces; fragments of the same motion
       chain strongly prefer the same lane."""
    if len(t) == 0:
        return pd.Series(dtype=int)
    num = numbers.reindex(t.index).to_numpy(dtype=float, copy=True)
    Dm, Om = _pair_distances(t, fps, s, motion_only=True)
    chain = _agglomerate(Dm, Om, num.copy(), s.id_link_threshold, single=True)
    lanes: list[list[dict]] = [[] for _ in range(s.max_players_per_team)]
    lane_num = [np.nan] * s.max_players_per_team
    return pd.Series(_pack(_items(t, num, chain), lanes, lane_num, fps, s), index=t.index)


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
                       s: Settings, roster: dict[str, str] | None = None,
                       read_numbers: dict[str, int] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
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
    dup = find_duplicates(df[df.track_id.isin(t.index[t.status == "player"])])
    t.loc[t.index.isin(dup), "status"] = "duplicate box"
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
    read_numbers = read_numbers or {}
    # names: hand-written roster > per-slot reading (numbers stage) > on-the-fly OCR votes
    t.loc[t.slot.isin(list(read_numbers)), "number"] = t.slot.map(read_numbers)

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
