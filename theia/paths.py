"""Where everything lives.

    models/                           weights, OpenVINO exports, hub caches (never committed)
    data/games/<game>/                one match (never committed)
        game.json                     source video, team names, sets, settings overrides
        source/                       link to the original video
        calib/<court>.json|.png       one calibration per camera position
        sets/<set>/                   one independently processable piece (set / half / camera position)
            set.json                  start, end, which calibration
            cache/                    expensive stage outputs: detections, balls, ocr, appearance, pose, whistles
            analysis/                 cheap, re-computable: tracks, rallies, touches, stats
            renders/                  birdseye.mp4
            roster.json, roster.png   hand-labelled player names for this set
            run.log
        match/                        stats merged over all sets

Roots default to ./data and ./models and can be moved with THEIA_DATA / THEIA_MODELS.
Sets share nothing but the read-only video and calibration, so they can run in parallel.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path


def data_root() -> Path:
    return Path(os.environ.get("THEIA_DATA", "data")).resolve()


def models_root() -> Path:
    p = Path(os.environ.get("THEIA_MODELS", "models")).resolve()
    p.mkdir(parents=True, exist_ok=True)
    return p


def model_path(name: str) -> str:
    """Bare weight names ('yolo11s.pt') live in models/; explicit paths are used as given."""
    p = Path(name)
    if p.is_absolute() or len(p.parts) > 1:
        return str(p)
    return str(models_root() / p)


def _check_id(kind: str, value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", value):
        raise ValueError(f"{kind} id {value!r}: use letters, digits, '.', '_' or '-'")
    return value


@dataclass
class SetPaths:
    root: Path

    @property
    def id(self) -> str:
        return self.root.name

    @property
    def config(self) -> Path:
        return self.root / "set.json"

    @property
    def cache(self) -> Path:
        return self._dir("cache")

    @property
    def analysis(self) -> Path:
        return self._dir("analysis")

    @property
    def renders(self) -> Path:
        return self._dir("renders")

    @property
    def roster(self) -> Path:
        return self.root / "roster.json"

    @property
    def log(self) -> Path:
        return self.root / "run.log"

    def _dir(self, name: str) -> Path:
        p = self.root / name
        p.mkdir(parents=True, exist_ok=True)
        return p

    def load(self) -> dict:
        return json.loads(self.config.read_text())


@dataclass
class Game:
    root: Path

    @classmethod
    def open(cls, game_id: str) -> "Game":
        g = cls(data_root() / "games" / _check_id("game", game_id))
        if not g.config.exists():
            raise FileNotFoundError(f"no game {game_id!r} (expected {g.config}); create it with `theia game new`")
        return g

    @classmethod
    def create(cls, game_id: str, video: str | Path, team_a: str = "A", team_b: str = "B") -> "Game":
        g = cls(data_root() / "games" / _check_id("game", game_id))
        video = Path(video).expanduser().resolve()
        if not video.exists():
            raise FileNotFoundError(video)
        (g.root / "source").mkdir(parents=True, exist_ok=True)
        link = g.root / "source" / video.name
        if not link.exists():
            link.symlink_to(video)
        cfg = {"id": g.id, "video": str(video), "teams": {"A": team_a, "B": team_b}, "sets": {}, "settings": {}}
        if g.config.exists():  # keep sets/settings when re-creating
            old = json.loads(g.config.read_text())
            cfg = {**old, "video": str(video), "teams": {"A": team_a, "B": team_b}}
        g.save(cfg)
        return g

    @property
    def id(self) -> str:
        return self.root.name

    @property
    def config(self) -> Path:
        return self.root / "game.json"

    def load(self) -> dict:
        return json.loads(self.config.read_text())

    def save(self, cfg: dict) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        self.config.write_text(json.dumps(cfg, indent=2))

    @property
    def video(self) -> str:
        return self.load()["video"]

    def calib(self, name: str) -> Path:
        d = self.root / "calib"
        d.mkdir(parents=True, exist_ok=True)
        return d / f"{_check_id('calibration', name)}.json"

    def set(self, set_id: str) -> SetPaths:
        return SetPaths(self.root / "sets" / _check_id("set", set_id))

    def add_set(self, set_id: str, court: str, start: int, end: int | None) -> SetPaths:
        if not self.calib(court).exists():
            raise FileNotFoundError(f"calibration {court!r} missing; run `theia calibrate {self.id} --name {court}`")
        sp = self.set(set_id)
        sp.root.mkdir(parents=True, exist_ok=True)
        sp.config.write_text(json.dumps({"court": court, "start": start, "end": end}, indent=2))
        cfg = self.load()
        cfg["sets"][set_id] = {"court": court, "start": start, "end": end}
        self.save(cfg)
        return sp

    def sets(self) -> list[str]:
        return list(self.load().get("sets", {}))

    @property
    def match(self) -> Path:
        p = self.root / "match"
        p.mkdir(parents=True, exist_ok=True)
        return p
