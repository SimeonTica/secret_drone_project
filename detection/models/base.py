"""Model-agnostic detector interface.

Everything outside `detection/models/` (tiling, merging, evaluation, geolocation)
talks only to this interface, so swapping D-FINE for RF-DETR is a config change.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass
class Detections:
    """Person detections in pixel coordinates of whatever image they refer to."""

    boxes: np.ndarray   # (N, 4) float32, xyxy
    scores: np.ndarray  # (N,) float32

    @classmethod
    def empty(cls) -> "Detections":
        return cls(np.zeros((0, 4), np.float32), np.zeros((0,), np.float32))

    def __len__(self) -> int:
        return len(self.scores)


class Detector(ABC):
    """A person detector that runs on a batch of square tiles."""

    #: Side length the model expects (640 for D-FINE/DEIM, 616 or 672 for RF-DETR).
    input_size: int

    @abstractmethod
    def predict(self, tiles: np.ndarray) -> list[Detections]:
        """Detect people in a batch of tiles.

        Args:
            tiles: (B, input_size, input_size, 3) uint8 RGB. Model-specific
                preprocessing (normalisation, layout) happens inside the adapter.

        Returns:
            One `Detections` per tile, boxes in tile pixel coordinates,
            with no score threshold applied (the pipeline thresholds).
        """
