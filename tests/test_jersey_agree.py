import numpy as np

from theia.jersey import JerseyReader


class Fake:
    def __init__(self, *reads):
        self.reads = iter(reads)

    def recognise(self, img):
        return next(self.reads)


def read(*reads):
    reader = JerseyReader.__new__(JerseyReader)  # the constructor would load, or download, a model
    reader.impl = Fake(*reads)
    crop = np.random.default_rng(0).integers(0, 255, (64, 48, 3), np.uint8)
    return reader.read_crop(crop)


def test_weak_agreement_is_no_read():
    assert read(("7", 0.4), ("7", 0.6)) == []


def test_agreement_or_one_sure_read():
    assert read(("7", 0.5), ("7", 0.6)) == [(7, 0.6)]
    assert read(("7", 0.4), ("9", 0.8)) == [(9, 0.8)]
