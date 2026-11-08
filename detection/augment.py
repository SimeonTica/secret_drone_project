"""Training augmentations of our own, used by DEIM through `patches/deim_small_safe_zoomout.patch`.

SmallSafeZoomOut: zoom out (shrink the tile onto a bigger canvas) only when that cannot make
anybody too small to see. Plain zoom-out shrinks every person in the tile, so a 12-px WiSARD
person would become ~8 px: noise the model is then pushed to "find" (false alarms). Here a tile
is only shrunk when its smallest person is >= `min_person_px` (sqrt(w*h)), so with
`max_ratio` 1.6 nobody ends up below ~15 px. In practice it turns the big HERIDAL / NOMAD /
SARD people into small people in new scenes: the combination the training data lacks.

The border is filled with the tile's mean colour (no black frames, which real images never have).
Empty tiles may be shrunk too (more varied background at the new scale).

Works on DEIM's samples `(image, target, dataset)` with a PIL image (or tensor) and
`target["boxes"]` as torchvision BoundingBoxes; the boxes are shifted with the image.
"""

from __future__ import annotations

import math
import random
from typing import Any

import numpy as np
import torch
import torchvision.transforms.v2.functional as F
from PIL import Image as PILImage


class SmallSafeZoomOut(torch.nn.Module):
    def __init__(self, p: float = 0.3, max_ratio: float = 1.6, min_person_px: float = 24.0) -> None:
        super().__init__()
        if max_ratio < 1.0:
            raise ValueError("max_ratio must be >= 1")
        self.p = p
        self.max_ratio = max_ratio
        self.min_person_px = min_person_px

    def __repr__(self) -> str:
        return (f"{type(self).__name__}(p={self.p}, max_ratio={self.max_ratio}, "
                f"min_person_px={self.min_person_px})")

    def smallest_person_px(self, boxes: torch.Tensor) -> float:
        """sqrt(w*h) of the smallest box (XYXY); inf for an empty tile."""
        if boxes.numel() == 0:
            return math.inf
        w = (boxes[:, 2] - boxes[:, 0]).clamp(min=0)
        h = (boxes[:, 3] - boxes[:, 1]).clamp(min=0)
        return float(torch.sqrt(w * h).min())

    @staticmethod
    def _mean_fill(img: Any):
        if isinstance(img, PILImage.Image):
            arr = np.asarray(img.convert("RGB"), dtype=np.float64)   # float32 sums drift on 400k pixels
            return [int(round(v)) for v in arr.reshape(-1, 3).mean(0)]
        t = img.double().reshape(img.shape[-3], -1).mean(1)          # tensor C x H x W
        return [float(v) for v in t]

    def forward(self, *inputs: Any) -> Any:
        sample = inputs if len(inputs) > 1 else inputs[0]
        img, target, *rest = sample
        if random.random() >= self.p:
            return sample
        boxes = target.get("boxes") if isinstance(target, dict) else None
        if boxes is not None and self.smallest_person_px(boxes) < self.min_person_px:
            return sample

        h, w = F.get_size(img)
        ratio = random.uniform(1.0, self.max_ratio)
        new_w, new_h = int(round(w * ratio)), int(round(h * ratio))
        left = random.randint(0, new_w - w)
        top = random.randint(0, new_h - h)
        padding = [left, top, new_w - w - left, new_h - h - top]

        img = F.pad(img, padding, fill=self._mean_fill(img))
        if boxes is not None:
            target = dict(target)
            target["boxes"] = F.pad(boxes, padding)                # shifts boxes, grows canvas_size
        return (img, target, *rest)


class NaturalColorJitter(torch.nn.Module):
    """Light / camera / season variation without DEIM's channel swapping.

    DEIM's RandomPhotometricDistort also permutes the RGB channels (pink forests, cyan grass):
    colours real images never have. This keeps brightness, contrast, saturation and a small hue
    shift only, applied to a share `p` of the tiles; boxes are untouched.
    """

    def __init__(self, p: float = 0.5, brightness: float = 0.3, contrast: float = 0.3,
                 saturation: float = 0.4, hue: float = 0.03) -> None:
        super().__init__()
        from torchvision.transforms.v2 import ColorJitter
        self.p = p
        self.jitter = ColorJitter(brightness=brightness, contrast=contrast, saturation=saturation, hue=hue)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(p={self.p}, {self.jitter!r})"

    def forward(self, *inputs: Any) -> Any:
        sample = inputs if len(inputs) > 1 else inputs[0]
        img, *rest = sample
        if random.random() >= self.p:
            return sample
        return (self.jitter(img), *rest)
