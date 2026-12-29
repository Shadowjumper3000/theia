def _rallies(*starts):
    import pandas as pd

    n = len(starts)
    return pd.DataFrame({"rally": range(1, n + 1), "start_s": starts, "serving_team": ["A"] * n, "winner": ["A"] * n})


def _old_fixes(tmp_path, monkeypatch, f):
    import json

    monkeypatch.setenv("THEIA_HOME", str(tmp_path))
    (tmp_path / "input" / "web").mkdir(parents=True)
    (tmp_path / "input" / "web" / "s_rally_fixes.json").write_text(json.dumps(f))


def test_rally_fix_follows_a_shifted_start(tmp_path, monkeypatch):
    _old_fixes(tmp_path, monkeypatch, {"200": {"winner": "B"}})
    from theia import fixes

    out = fixes.apply("s", _rallies(170.0, 199.0))
    assert list(out.winner) == ["A", "B"] and out.attrs["unmatched"] == []


def test_rally_fixes_two_rallies_close_together(tmp_path, monkeypatch):
    _old_fixes(tmp_path, monkeypatch, {"300": {"winner": "B"}, "305": {"ignore": True}})
    from theia import fixes

    out = fixes.apply("s", _rallies(299.5, 304.5))
    assert list(out.winner) == ["B", "A"] and list(out.ignore) == [False, True]
    out = fixes.apply("s", _rallies(299.0, 301.2))  # 300 fits both about equally: applied to neither
    assert list(out.winner) == ["A", "A"] and out.attrs["unmatched"][0]["why"] == "two rallies are about equally close"
    out = fixes.apply("s", _rallies(302.5))  # between the two fixes: out of reach of both
    assert not out.fixed.any() and len(out.attrs["unmatched"]) == 2


def test_rally_fix_without_a_rally_is_reported_and_kept(tmp_path, monkeypatch, capsys):
    _old_fixes(tmp_path, monkeypatch, {"400": {"ignore": True, "source": "sheet"}})
    from theia import fixes

    out = fixes.apply("s", _rallies(395.0, 420.0))  # merged into the rally before
    assert not out.ignore.any() and out.attrs["unmatched"][0]["time_s"] == 400
    assert "NOT applied" in capsys.readouterr().err
    fixes.save("s", 420.0, {"winner": "B"})
    assert "400" in fixes.load("s")


def test_rally_fix_save_and_clear_after_a_shift(tmp_path, monkeypatch):
    _old_fixes(tmp_path, monkeypatch, {"200": {"winner": "B", "serving_team": "B", "source": "sheet"}})
    from theia import fixes

    fixes.save("s", 199.0, {"winner": "A"})  # hand change on top of the sheet's fix
    assert fixes.load("s") == {"199.00": {"winner": "A", "serving_team": "B"}}
    fixes.save("s", 199.4, {"winner": "B", "source": "sheet"})  # redoing the sheet keeps the hand fix
    fixes.drop_source("s", "sheet")
    assert fixes.load("s") == {"199.00": {"winner": "A", "serving_team": "B"}}
    fixes.save("s", 199.4, None)
    assert fixes.load("s") == {}


def test_rally_fix_stays_off_the_added_rally_at_the_same_time(tmp_path, monkeypatch):
    _old_fixes(tmp_path, monkeypatch, {"500": {"winner": "B", "source": "sheet"}})
    from theia import fixes

    fixes.set_adds("s", [{"start_s": 500.0, "end_s": 503.0, "serving_team": "A", "winner": "A"}])
    out = fixes.apply("s", _rallies(501.0))
    assert list(out[out.added].winner) == ["A"] and list(out[~out.added].winner) == ["B"]
    fixes.save("s", 500.0, {"ignore": True}, added=True)
    out = fixes.apply("s", _rallies(501.0))
    assert list(out[out.added].ignore) == [True] and list(out[~out.added].ignore) == [False]
