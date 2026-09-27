"""Manual roster labelling: a contact sheet of every player slot + a JSON to fill in.

Automatic jersey reading is unreliable from far away, but a person can name 12 players
from a sheet of crops in a minute. Filled-in names override OCR (see identity.load_roster).
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .analyze import Analysis

CELL_W, CELL_H = 120, 200


def _samples(rows, k: int = 4):
    """k large boxes of a slot, spread over time."""
    rows = rows.assign(h=rows.y2 - rows.y1).sort_values("h", ascending=False)
    picked: list = []
    for r in rows.itertuples():
        if all(abs(r.frame - p.frame) > 150 for p in picked):
            picked.append(r)
        if len(picked) == k:
            break
    return picked


def make_roster(video: str | Path, a: Analysis, out_dir: str | Path) -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    slots = a.players.groupby("slot")
    wanted = {name: _samples(g) for name, g in slots}
    frames = sorted({p.frame for ps in wanted.values() for p in ps})
    cap = cv2.VideoCapture(str(video))
    images = {}
    for f in frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read()
        if ok:
            images[f] = img
    cap.release()

    lines = []
    for name in sorted(wanted, key=lambda n: (n[0], int(n.split("P")[-1]) if "P" in n else 0)):
        cells = []
        for p in wanted[name]:
            img = images.get(p.frame)
            if img is None:
                continue
            x1, y1, x2, y2 = (max(0, int(v)) for v in (p.x1, p.y1, p.x2, p.y2))
            cells.append(cv2.resize(img[y1:y2, x1:x2], (CELL_W, CELL_H)))
        cells += [np.zeros((CELL_H, CELL_W, 3), np.uint8)] * (4 - len(cells))
        label = np.full((CELL_H, 150, 3), 40, np.uint8)
        g = a.players[a.players.slot == name]
        num = g.number.dropna()
        cv2.putText(label, name, (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(label, f"ocr: {int(num.iloc[0])}" if len(num) else "ocr: ?", (10, 125),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)
        lines.append(np.hstack([label, *cells]))
    sheet_path = out_dir / "roster.png"
    cv2.imwrite(str(sheet_path), np.vstack(lines) if lines else np.zeros((10, 10, 3), np.uint8))

    json_path = out_dir / "roster.json"
    current = json.loads(json_path.read_text()) if json_path.exists() else {}
    template = {name: current.get(name) for name in sorted(wanted)}
    json_path.write_text(json.dumps(template, indent=2))
    return sheet_path, json_path
