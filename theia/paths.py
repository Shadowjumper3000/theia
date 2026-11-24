"""Where everything lives. Four clearly separated top-level folders:

    input/<game>/                 what you create or edit
        game.json                 video path, team names, sets (time range + calibration), setting overrides
        court1.json, court1.png   one calibration per camera position (+ overlay to check it)
        set1_roster.json          hand-written player names for a set (optional)
    work/<game>/<set>/            machine data: detections, tracks, pose, whistles, ... (the slow part lives here)
    output/<game>/                what you look at
        set1_birdseye.mp4, set1_stats.xlsx, set1_stats.csv, set1_rallies.csv, set1_touches.csv, set1_roster.png
        match_stats.xlsx, match_stats.csv, match_rallies.csv
    models/                       weights, OpenVINO exports, downloaded model caches

All four are git-ignored and sit under THEIA_HOME (default: the current directory).
Sets share nothing but the read-only video and calibrations, so they can run in parallel.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path


def home() -> Path:
    return Path(os.environ.get("THEIA_HOME", ".")).resolve()


def _dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def models_root() -> Path:
    return _dir(home() / "models")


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
    game: str
    id: str

    @property
    def work(self) -> Path:
        """Machine data of this set (detections, tracks, pose, whistles, run.log)."""
        return _dir(home() / "work" / self.game / self.id)

    def out(self, name: str) -> Path:
        """A human-facing result: output/<game>/<set>_<name>."""
        return _dir(home() / "output" / self.game) / f"{self.id}_{name}"

    @property
    def roster(self) -> Path:
        return home() / "input" / self.game / f"{self.id}_roster.json"

    @property
    def log(self) -> Path:
        return self.work / "run.log"


@dataclass
class Game:
    id: str

    @property
    def root(self) -> Path:
        return home() / "input" / self.id

    @property
    def config(self) -> Path:
        return self.root / "game.json"

    @property
    def output(self) -> Path:
        return _dir(home() / "output" / self.id)

    @classmethod
    def open(cls, game_id: str) -> "Game":
        g = cls(_check_id("game", game_id))
        if not g.config.exists():
            raise FileNotFoundError(f"no game {game_id!r} (expected {g.config}); create it with `theia game new`")
        return g

    @classmethod
    def create(cls, game_id: str, video: str | Path, team_a: str = "A", team_b: str = "B") -> "Game":
        g = cls(_check_id("game", game_id))
        video = Path(video).expanduser().resolve()
        if not video.exists():
            raise FileNotFoundError(video)
        cfg = {"id": g.id, "video": str(video), "teams": {"A": team_a, "B": team_b}, "sets": {}, "settings": {}}
        if g.config.exists():  # keep sets / settings when re-creating
            cfg = {**g.load(), "video": str(video), "teams": {"A": team_a, "B": team_b}}
        g.save(cfg)
        return g

    def load(self) -> dict:
        return json.loads(self.config.read_text())

    def save(self, cfg: dict) -> None:
        _dir(self.root)
        self.config.write_text(json.dumps(cfg, indent=2))

    @property
    def video(self) -> str:
        return self.load()["video"]

    def calib(self, name: str) -> Path:
        return _dir(self.root) / f"{_check_id('calibration', name)}.json"

    def set(self, set_id: str) -> SetPaths:
        return SetPaths(self.id, _check_id("set", set_id))

    def set_config(self, set_id: str) -> dict:
        sets = self.load().get("sets", {})
        if set_id not in sets:
            raise KeyError(f"no set {set_id!r} in {self.id}; add it with `theia set add`")
        return sets[set_id]

    def video_for(self, set_id: str) -> str:
        """A set can have its own video file (one recording per set); default: the game's."""
        return self.set_config(set_id).get("video") or self.video

    def add_set(self, set_id: str, court: str | None, start: int, end: int | None,
                video: str | Path | None = None) -> SetPaths:
        """court may be None for now (labelling needs no calibration; analysis does)."""
        if court is not None and not self.calib(court).exists():
            raise FileNotFoundError(f"calibration {court!r} missing; run `theia calibrate {self.id} --name {court}`")
        cfg = self.load()
        entry = {"court": court, "start": start, "end": end}
        if video is not None:
            video = Path(video).expanduser().resolve()
            if not video.exists():
                raise FileNotFoundError(video)
            entry["video"] = str(video)
        cfg["sets"][_check_id("set", set_id)] = entry
        self.save(cfg)
        return self.set(set_id)

    def sets(self) -> list[str]:
        return [k for k, v in self.load().get("sets", {}).items() if not v.get("hidden")]  # hidden: footage that is not a set
