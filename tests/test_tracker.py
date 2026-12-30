import numpy as np

from theia.detect import PersonTracker


def _boxes(*xs):
    return np.array([[x, 100, x + 40, 200] for x in xs], float).reshape(-1, 4)


def test_ids_stay_through_motion_and_a_short_gap():
    t = PersonTracker(fps=30, activation=0.3)
    ids = []
    for f in range(30):
        xs = (100 + 3 * f, 600 - 3 * f)
        ids.append({i for _, i, _ in t.update(_boxes(*xs), np.array([0.9, 0.9]))})
    for _ in range(20):  # both unseen for less than the 2 s buffer
        assert t.update(_boxes(), np.empty(0)) == []
    back = t.update(_boxes(100 + 3 * 50, 600 - 3 * 50), np.array([0.9, 0.9]))
    assert ids[0] == ids[-1] == {i for _, i, _ in back} == {1, 2}


def test_returns_the_detected_boxes_and_forgets_after_the_buffer():
    t = PersonTracker(fps=10, activation=0.3, buffer_s=1.0)
    (box, first, conf), = t.update(_boxes(100), np.array([0.8]))
    assert box.tolist() == [100, 100, 140, 200] and round(conf, 3) == 0.8
    for _ in range(15):
        t.update(_boxes(), np.empty(0))
    t.update(_boxes(100), np.array([0.8]))
    (_, again, _), = t.update(_boxes(100), np.array([0.8]))
    assert again != first
