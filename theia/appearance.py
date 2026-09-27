"""Per-player appearance samples taken during detection: an embedding for re-identification
and the jersey colour. Identity is resolved offline from these (see identity.py)."""
from __future__ import annotations

import cv2
import numpy as np

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def torso_color(frame: np.ndarray, box) -> np.ndarray:
    """Median Lab colour of the shirt: upper-middle of the box, away from arms and head."""
    fh, fw = frame.shape[:2]
    x1, y1, x2, y2 = np.clip(box, 0, [fw, fh, fw, fh])
    w, h = x2 - x1, y2 - y1
    crop = frame[int(y1 + 0.2 * h): int(y1 + 0.5 * h), int(x1 + 0.25 * w): int(x2 - 0.25 * w)]
    if crop.size == 0:
        return np.full(3, np.nan, dtype=np.float32)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    return np.median(lab, axis=0)


class AppearanceEncoder:
    """Generic ImageNet MobileNetV3 features as a re-ID embedding.

    Not trained for person re-identification, but teammates in identical kit still differ
    in skin, hair, shorts, knee pads and shoes, and the offline linker combines this with
    motion and jersey numbers. A dedicated re-ID net (OSNet) is a drop-in upgrade.
    """

    size = (128, 256)  # (w, h), the usual person re-ID aspect

    def __init__(self):
        import torch
        from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

        from .paths import models_root

        torch.hub.set_dir(str(models_root() / "torch"))  # pretrained weights go to models/, not ~/.cache
        self.torch = torch
        net = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
        self.net = torch.nn.Sequential(net.features, torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten()).eval()

    def embed(self, frame: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        """(k, 576) float16, L2-normalised."""
        fh, fw = frame.shape[:2]
        crops = []
        for b in boxes:
            x1, y1, x2, y2 = np.clip(b, 0, [fw, fh, fw, fh]).astype(int)
            crop = frame[y1:max(y2, y1 + 1), x1:max(x2, x1 + 1)]
            crop = cv2.cvtColor(cv2.resize(crop, self.size), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
            crops.append((crop - _MEAN) / _STD)
        x = self.torch.from_numpy(np.stack(crops).transpose(0, 3, 1, 2))
        with self.torch.inference_mode():
            e = self.net(x).numpy()
        e /= np.linalg.norm(e, axis=1, keepdims=True) + 1e-9
        return e.astype(np.float16)
