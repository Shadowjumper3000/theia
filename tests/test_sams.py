import glob

import pytest

from theia.sams import order


def test_order_from_turn_end_scores():
    # A serves first and loses at once (turn end 0); B scores 1 and loses serve; A 0->2; B 1->2
    assert order([0, 2], [1, 2], True) == "BAAB"
    assert order([1], [0], False) == "A"


def test_real_sheet_if_present():
    f = glob.glob("data/scoresheets/*/sheet.pdf")
    if not f:
        pytest.skip("no scoresheet pdf")
    from theia.sams import parse

    sets = parse(f[0])["sets"]
    assert all(s["points"].count("A") == s["score_A"] and s["points"].count("B") == s["score_B"] for s in sets)
