"""All tables of the benchmark -> work/bench2/REPORT.md."""
from __future__ import annotations

import common as C  # first: thread limits must be set before numpy loads
import pandas as pd

import balls as B
import extras as E
import numbers_bench as N
import players as P

BALL_ROWS = ["V1-3f 10", "V1-3f 3head", "FastV1-3f 3head", "V4c-9f @30", "GridV2b-9f @30", "GridV3-9f @30",
             "V1>GridV3 10", "V1+GridV3 10", "V1>GridV3 3head"]
RATE_ROWS = ["V1-3f 10", "V1-3f 30", "GridV3-9f @30", "GridV3-9f @15", "GridV3-9f @10", "V4c-9f @30", "V4c-9f @10",
             "GridV3@roi @30", "RAVEL-9f @30"]


def table(df: pd.DataFrame, digits: int = 2) -> str:
    df = df.reset_index()
    cell = lambda v: f"{v:.{digits}f}" if isinstance(v, float) and not pd.isna(v) else ("-" if pd.isna(v) else str(v))
    head = [" ".join(str(x) for x in c if str(x)) if isinstance(c, tuple) else str(c) for c in df.columns]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def players_section() -> str:
    d = P.score()
    at = d[d.conf == 0.3]
    order = [str(s) for s in P.SIZES] + list(P.EXTRA)
    by = lambda col: at.pivot_table(index="setting", columns=["split", col], values="hit").reindex(order)
    conf = d[d.setting.isin(["1280", "1920"])].pivot_table(index=["setting", "conf"], columns="split", values="hit")
    n = at[at.setting == "1280"].groupby(["split", "view", "height"]).size()
    secs = at.groupby("setting").secs.mean().reindex(order)
    return "\n\n".join([
        "## Players: recall of on-court players on still frames (YOLO11s, confidence 0.3)",
        table(by("view")), "By player height in the image:", table(by("height")),
        "By confidence:", table(conf), "Reference boxes per split, view and height:", table(n.to_frame("n")),
        "Seconds per frame (shared host, load 10 to 37: only roughly comparable):", table(secs.to_frame("s"), 1)])


def _ball(t: pd.DataFrame, p: pd.DataFrame, rows: list[str], by: list[str], videos=None) -> pd.DataFrame:
    if videos:
        t, p = t[t.video.isin(videos)], p[p.video.isin(videos)]
    keys = [r + " t0.5" for r in rows]
    a = t.groupby(["config", *by])[["found", "touches", "candidates"]].sum()
    b = p.groupby(["config", *by])[["t_hit", "t_false", "visible"]].sum()
    j = a.join(b, how="outer")
    out = pd.DataFrame({"touches": j.touches, "touch recall": j.found / j.touches, "cand/touch": j.candidates / j.touches,
                        "ball frames": j.visible, "ball recall": j.t_hit / j.visible,
                        "precision": j.t_hit / (j.t_hit + j.t_false)})
    return out[out.index.get_level_values(0).isin(keys)].reindex(keys, level=0) if by else out.reindex(keys).dropna(how="all")


def balls_section() -> str:
    t, p = B.score_touches(), B.score_positions()
    speed = {}
    for name in C.BALL_MODELS:
        s = name.split()[0]
        x = [pd.read_json(f, typ="series").secs_per_frame for f in (C.OUT / "balls2").glob(f"{s}_30_*.json")]
        if x:
            speed[s] = pd.Series(x).median()
    return "\n\n".join([
        "## Ball (threshold 0.5; recall / precision after the pipeline's ball tracker)",
        table(_ball(t, p, BALL_ROWS, ["split"])), "By view:", table(_ball(t, p, BALL_ROWS, ["view", "split"])),
        "Frame rate, court crop and RAVEL, on game_1 only:", table(_ball(t, p, RATE_ROWS, [], ["game_1"])),
        "Network seconds per frame (3-frame nets: one call per window):",
        table(pd.Series(speed, name="s").to_frame(), 3)])


def tracking_section() -> str:
    d = N.score_tracks()
    keys = ["stride", "activation", "buffer_s", "match"]
    g = d.groupby([*keys, "split"])[["tracks", "per_frame", "median_s", "long_share"]].mean()
    return "\n\n".join(["## Tracking on 8 s clips (proxies, no ground truth; base = 1, 0.3, 2.0, 0.8)", table(g),
                        "Identity-switch proxy (share of boxes off their track's shirt colour):",
                        table(N.score_switches().groupby(["match", "split"])[["off", "boxes"]].sum()
                              .assign(share=lambda x: x.off / x.boxes), 3)])


def numbers_section() -> str:
    d = N.score_numbers()
    d["readable"] = d.truth.notna()
    d["right"] = d.readable & (d.number == d.truth)
    d["wrong"] = d.readable & d.number.notna() & (d.number != d.truth)
    d["unverifiable"] = ~d.readable & d.number.notna()
    g = d.groupby(["variant", "split"])[["readable", "right", "wrong", "unverifiable"]].sum()
    votes = []
    for variant, x in d.groupby("variant"):
        for min_votes, share in ((1, 0.5), (2, 0.5), (2, 0.7), (3, 0.5), (4, 0.8)):
            for split, y in x.groupby("split"):
                votes.append(dict(variant=variant, min_votes=min_votes, min_share=share, split=split,
                                  **N.vote_tracks(y, min_votes, share)))
    v = pd.DataFrame(votes)
    v = v[v.variant.isin(["current", "current+up64", "current+fused5", "tall"])].set_index(
        ["variant", "min_votes", "min_share", "split"])
    rules = []
    for name, rule in {"agree>=0.3 (before)": {}, "agree>=0.5 (new)": {"agree": 0.5}, "single>=0.5": {"single": 0.5}, "single>=0.9": {"single": 0.9},
                       "agree>=0.6": {"agree": 0.6}, "min sharpness 0": {"min_sharp": 0.0},
                       "min sharpness 100": {"min_sharp": 100.0}}.items():
        r = N.score_numbers(rule)
        for (variant, split), x in r[r.variant.isin(["current", "current+up64"])].groupby(["variant", "split"]):
            rules.append(dict(rule=name, variant=variant, split=split, right=int((x.number == x.truth).sum()),
                              wrong=int((x.truth.notna() & x.number.notna() & (x.number != x.truth)).sum()),
                              unverifiable=int((x.truth.isna() & x.number.notna()).sum())))
    heights = d[d.variant == "current"].assign(height=lambda x: pd.cut(x.box_h, [0, 150, 220, 5000],
                                                                       labels=["100-150", "150-220", ">220"]))
    h = heights.groupby(["view", "height"], observed=True)[["readable", "right", "wrong"]].sum()
    h["crops"] = heights.groupby(["view", "height"], observed=True).size()
    colour = d.groupby(["variant", "shirt", "split"])[["readable", "right", "wrong", "unverifiable"]].sum()
    tracks = []
    for (variant, shirt, split), x in d.groupby(["variant", "shirt", "split"]):
        legible = x[x.readable]
        tracks.append(dict(variant=variant, shirt=shirt, split=split, **{
            "legible tracks": legible.groupby(["video", "track"]).ngroups,
            "tracks read right": legible[legible.right].groupby(["video", "track"]).ngroups,
            "players (video+number)": legible.groupby(["video", "truth"]).ngroups,
            "players read right": legible[legible.right].groupby(["video", "truth"]).ngroups}))
    return "\n\n".join(["## Jersey numbers: single crops of near players", table(g), "By shirt colour:", table(colour),
                        "Tracks and distinct players:", table(pd.DataFrame(tracks).set_index(["variant", "shirt", "split"])),
                        "Acceptance rule (current+up64 is what theia/who.py reads):",
                        table(pd.DataFrame(rules).set_index(["rule", "variant", "split"])), "By view and box height:", table(h),
                        "Per track vote (tracks with a readable number):", table(v)])


def follow_section() -> str:
    d = E.score_follow()
    g = d.groupby(["strategy", "split"])[["readable", "right", "wrong", "on_unreadable"]].sum()
    n = d.groupby(["strategy", "split"]).size()
    return "\n\n".join(["## Which frames to read: saved touches of game_1 (tuning) and game_3 (held out)",
                        table(g.assign(players=n))])


def zones_section() -> str:
    parts = ["## False balls on people (judged frames)"]
    for label, tag, mode in (("V1 (current)", "V1-3f_30", "10"), ("GridV3", "GridV3-9f_30", "all"),
                             ("V1>GridV3 (new)", "V1-3f_30>GridV3-9f_30", "10")):
        d = E.score_zones(tag, mode, 0.5)
        d["kind"] = d.true.map({True: "true ball", False: "false"})
        parts += [f"{label}: candidates by zone", table(d.pivot_table(index="zone", columns="kind", values="video",
                                                                       aggfunc="size", fill_value=0))]
        parts += [f"{label}: candidates each rule keeps", table(d.groupby("kind")[list(E.RULES)].sum().T)]
    return "\n\n".join(parts)


if __name__ == "__main__":
    C.prepare()
    out = []
    for section in (players_section, balls_section, zones_section, tracking_section, numbers_section, follow_section):
        try:
            out.append(section())
        except FileNotFoundError as e:
            out.append(f"{section.__name__}: missing {e.filename}")
    text = "# theia multi-view benchmark\n\n" + "\n\n".join(out) + "\n"
    (C.OUT / "REPORT.md").write_text(text)
    print(text)
