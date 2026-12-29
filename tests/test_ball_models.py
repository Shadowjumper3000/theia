import numpy as np
import pandas as pd

from theia.vballnet import decode_grid, prefer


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
