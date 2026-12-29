"""Jersey number reading.

Pipeline per player crop: skip illegible crops (too small / blurred) -> locate the
number on the shirt (pixels far in colour from the shirt itself) -> pad the digit
region to a text-line shape -> recognise. PARSeq (a scene-text recogniser) handles
low-contrast print far better than EasyOCR; EasyOCR stays as a fallback backend.
Reads are voted per player slot later, so a slot needs only a few good reads.
"""
from __future__ import annotations

import re

import cv2
import numpy as np


def legible(crop: np.ndarray, min_h: int = 24, min_sharpness: float = 30.0) -> bool:
    if crop.size == 0 or crop.shape[0] < min_h:
        return False
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var() >= min_sharpness


def torso(frame: np.ndarray, box) -> np.ndarray:
    """Where numbers are printed (chest or back): below the shoulders, above the belly, off the arms."""
    fh, fw = frame.shape[:2]
    x1, y1, x2, y2 = np.clip(box, 0, [fw, fh, fw, fh])
    w, h = x2 - x1, y2 - y1
    return frame[int(y1 + 0.17 * h): int(y1 + 0.45 * h), int(x1 + 0.22 * w): int(x2 - 0.22 * w)]


def as_text_line(crop: np.ndarray, aspect: float = 2.0) -> np.ndarray:
    """Pad with the shirt colour to a line shape; recognisers expect wide inputs."""
    ch, cw = crop.shape[:2]
    pad = max(0, int(aspect * ch) - cw) // 2
    fill = np.median(crop.reshape(-1, 3), axis=0).tolist()
    return cv2.copyMakeBorder(crop, 0, 0, pad, pad, cv2.BORDER_CONSTANT, value=fill)


def contrast_boost(crop: np.ndarray) -> np.ndarray:
    gray = cv2.createCLAHE(2.5, (4, 4)).apply(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY))
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


class ParseqReader:
    def __init__(self):
        import torch

        from .paths import models_root

        torch.hub.set_dir(str(models_root() / "torch"))
        self.torch = torch
        self.model = torch.hub.load("baudm/parseq", "parseq", pretrained=True, trust_repo=True).eval()
        tok = self.model.tokenizer
        self.allowed = [tok._stoi[c] for c in "0123456789"] + [tok.eos_id]

    def recognise(self, img: np.ndarray) -> tuple[str, float]:
        torch = self.torch
        rgb = cv2.cvtColor(cv2.resize(img, (128, 32), interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB)
        x = torch.from_numpy(rgb).float().div(255).sub(0.5).div(0.5).permute(2, 0, 1)[None]
        with torch.inference_mode():
            logits = self.model(x)
            block = torch.ones(logits.shape[-1], dtype=torch.bool)
            block[self.allowed] = False
            logits[..., block] = -torch.inf  # digits only
            labels, confs = self.model.tokenizer.decode(logits.softmax(-1))
        return labels[0], float(confs[0].prod()) if len(confs[0]) else 0.0


class EasyOcrReader:
    def __init__(self):
        import easyocr

        from .paths import models_root

        self.reader = easyocr.Reader(["en"], gpu=False, verbose=False,
                                     model_storage_directory=str(models_root() / "easyocr"))

    def recognise(self, img: np.ndarray) -> tuple[str, float]:
        res = self.reader.recognize(img, allowlist="0123456789", detail=1)
        return (res[0][1], float(res[0][2])) if res else ("", 0.0)


class JerseyReader:
    def __init__(self, backend: str = "parseq"):
        self.impl = None
        if backend == "parseq":
            try:
                self.impl = ParseqReader()
            except Exception as e:  # no network / hub API change: degrade, don't abort a long run
                print(f"PARSeq unavailable ({e}); falling back to EasyOCR")
        if self.impl is None:
            self.impl = EasyOcrReader()

    def read(self, frame: np.ndarray, box) -> list[tuple[int, float]]:
        """Accept a number only if the plain and contrast-boosted crops agree, or one is very
        sure. Side views produce spurious '1's (an arm edge), so '1' needs more confidence."""
        return self.read_crop(torso(frame, box))

    def read_crop(self, crop: np.ndarray) -> list[tuple[int, float]]:
        """Number from an already cut chest/back crop."""
        if not legible(crop, min_h=20):
            return []
        (t1, c1), (t2, c2) = (self.impl.recognise(as_text_line(img)) for img in (crop, contrast_boost(crop)))
        if t1 == t2 and min(c1, c2) >= 0.5:  # agreeing reads below this were mostly false on the benchmark
            text, conf = t1, max(c1, c2)
        else:
            text, conf = (t1, c1) if c1 >= c2 else (t2, c2)
            if conf < 0.7:
                return []
        if not re.fullmatch(r"\d{1,2}", text) or not 0 < int(text) < 100:
            return []
        if text == "1" and conf < 0.75:
            return []
        return [(int(text), conf)]
