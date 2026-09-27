"""Turn raw person tracks into on-court players: court position, team, roster slot, number."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .court import Court
from .identity import Appearance, resolve_identities
from .settings import Settings


def build_players(dets: pd.DataFrame, ocr: pd.DataFrame, court: Court, fps: float, s: Settings,
                  app: Appearance | None = None, roster: dict[str, str] | None = None
                  ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (per-frame player rows, per-tracklet decisions).

    Rows: frame, track_id, box, cx/cy (court metres of the feet), team, slot, number, player_id.
    Without appearance data (older detection runs) fragments are only joined across
    short, physically plausible gaps."""
    cols = ["cx", "cy", "team", "slot", "number", "player_id"]
    if dets.empty:
        return dets.assign(**{c: [] for c in cols}), pd.DataFrame()
    foot = np.stack([(dets.x1 + dets.x2) / 2, dets.y2], axis=1)
    cxy = court.to_court(foot)
    df = dets.assign(cx=cxy[:, 0], cy=cxy[:, 1])
    return resolve_identities(df, app, ocr, fps, s, roster)
