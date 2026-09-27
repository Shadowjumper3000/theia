import pytest

from theia.court import Court
from theia.paths import Game, model_path


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("THEIA_HOME", str(tmp_path))
    video = tmp_path / "match.MP4"
    video.write_bytes(b"x")
    return tmp_path, video


def test_game_and_set_layout(env):
    tmp, video = env
    g = Game.create("2026-09-27_club", video, "Us", "Them")
    assert g.config == tmp / "input" / "2026-09-27_club" / "game.json"
    court = Court.from_points([(300, 900), (1620, 900), (1250, 300), (670, 300)], [(0, 0), (0, 9), (18, 9), (18, 0)])
    court.save(g.calib("court1"))
    assert (tmp / "input" / "2026-09-27_club" / "court1.json").exists()
    with pytest.raises(FileNotFoundError):
        g.add_set("set2", "court2", 0, None)  # calibration must exist first
    sp = g.add_set("set1", "court1", 0, 15195)
    assert sp.work == tmp / "work" / "2026-09-27_club" / "set1"
    assert sp.out("stats.xlsx") == tmp / "output" / "2026-09-27_club" / "set1_stats.xlsx"
    assert sp.roster == tmp / "input" / "2026-09-27_club" / "set1_roster.json"
    reopened = Game.open("2026-09-27_club")
    assert reopened.sets() == ["set1"]
    assert reopened.set_config("set1") == {"court": "court1", "start": 0, "end": 15195}
    assert reopened.load()["teams"] == {"A": "Us", "B": "Them"}


def test_ids_are_safe_and_models_resolve(env):
    tmp, video = env
    with pytest.raises(ValueError):
        Game.create("../escape", video)
    assert model_path("yolo11s.pt") == str(tmp / "models" / "yolo11s.pt")
    assert model_path("/abs/w.pt") == "/abs/w.pt"
    assert model_path("runs/best.pt") == "runs/best.pt"
