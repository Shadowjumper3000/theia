import numpy as np

from theia.court import Court, in_bounds, side_of


def test_homography_roundtrip(tmp_path):
    # a perspective-ish quad, like a camera behind the A endline
    image = [(300, 900), (1620, 900), (1250, 300), (670, 300)]
    court = Court.from_points(image, [(0, 0), (0, 9), (18, 9), (18, 0)])
    assert court.reprojection_error() < 1e-6
    pts = np.array([[9, 4.5], [3, 1], [17, 8]])
    assert np.allclose(court.to_court(court.to_image(pts)), pts)

    court.save(tmp_path / "c.json")
    assert np.allclose(Court.load(tmp_path / "c.json").H, court.H)


def test_sides_and_bounds():
    assert side_of(4) == "A" and side_of(13) == "B"
    assert in_bounds(18.03, 4, tol=0.05) and not in_bounds(18.2, 4, tol=0.05)


def test_lens_distortion_is_fitted():
    # ground truth: a court seen through a barrel-distorting wide lens (k1 < 0)
    truth = Court.from_points([(300, 900), (1620, 900), (1250, 300), (670, 300)],
                              [(0, 0), (0, 9), (18, 9), (18, 0)], k1=-0.15)
    court_pts = np.array([[0, 0], [0, 9], [18, 9], [18, 0], [9, 0], [9, 9], [6, 0], [6, 9], [12, 0], [12, 9]], float)
    fitted = Court.from_points(truth.to_image(court_pts), court_pts)
    assert abs(fitted.k1 + 0.15) < 0.01
    assert fitted.reprojection_error() < 0.02


def test_merge_keeps_numbered_players_and_separates_track_ids():
    import pandas as pd
    from theia.stats import COLUMNS, merge_stats

    def seg(players):
        df = pd.DataFrame(0, index=range(len(players)), columns=COLUMNS)
        df["player"], df["team"] = players, [p[0] for p in players]
        df["kills"] = 1
        return df

    m = merge_stats([seg(["A#7", "A-t3"]), seg(["A#7", "A-t3"])]).set_index("player")
    assert m.loc["A#7", "kills"] == 2
    assert m.loc["A-t3@1", "kills"] == 1 and m.loc["A-t3@2", "kills"] == 1
    assert m.loc["TEAM A", "kills"] == 4
