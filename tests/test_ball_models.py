import numpy as np
import pandas as pd

from theia.vballnet import decode_grid, prefer, warn_weak_balls


def test_decode_grid_returns_the_best_cell_of_every_frame():
    g = np.zeros((36, 4, 8), np.float32)
    g[4, 2, 6], g[5, 2, 6], g[6, 2, 6] = 0.9, 0.5, 0.25  # frame 1: confidence, x and y offset in cell (row 2, col 6)
    peaks = decode_grid(g)
    assert len(peaks) == 9
    assert np.allclose(peaks[1], ((6 + 0.5) / 8, (2 + 0.25) / 4, 0.9))
    assert peaks[0][2] == 0.0


def test_prefer_keeps_one_row_per_frame():
    cols = ["frame", "x", "conf"]
    first = pd.DataFrame([(2, 20.0, 0.9)], columns=cols)
    fallback = pd.DataFrame([(1, 1.0, 0.8), (2, 2.0, 0.8), (3, 3.0, 0.8)], columns=cols)
    assert prefer(first, fallback)[["frame", "x"]].values.tolist() == [[1, 1], [2, 20], [3, 3]]
    assert prefer(first.iloc[:0], fallback).equals(fallback)
    assert prefer(first, fallback.iloc[:0]).equals(first)


def test_a_stored_ball_file_without_the_second_network_is_reported(tmp_path, capsys):
    csv = tmp_path / "balls_vballnet.csv"
    rows = lambda *wh: pd.DataFrame([(i, 1.0, 1.0, w, h, 0.9) for i, (w, h) in enumerate(wh)],
                                    columns=["frame", "x", "y", "w", "h", "conf"]).to_csv(csv, index=False)
    rows((12.0, 11.0), (10.0, 9.0))  # first network only: every row has a box size
    warn_weak_balls(csv, "models/second.onnx")
    assert "second.onnx" in capsys.readouterr().out
    warn_weak_balls(csv, None)  # second network switched off on purpose
    rows((12.0, 11.0), (0.0, 0.0))  # one row from the second network
    warn_weak_balls(csv, "models/second.onnx")
    rows()  # no ball at all: nothing to judge
    warn_weak_balls(csv, "models/second.onnx")
    assert capsys.readouterr().out == ""
