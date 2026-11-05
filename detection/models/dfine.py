"""Adapter for D-FINE / DEIM models (official repo in third_party/DEIM). Milestone D3."""

import numpy as np

from detection.models.base import Detections, Detector


class DFineDetector(Detector):
    """Wraps a DEIM-D-FINE checkpoint behind the `Detector` interface.

    TODO (D3):
      - Load the model with DEIM's config system (`engine.core.YAMLConfig`) from
        `third_party/DEIM/configs/...` plus a checkpoint; keep `model.deploy()` and
        the postprocessor as in `third_party/DEIM/tools/inference/torch_inf.py`.
      - Preprocess: uint8 RGB → float [0, 1], NCHW, on the GPU.
      - Postprocess: keep the person class, return all boxes + scores (no threshold).
    """

    input_size = 640

    def __init__(self, config_path: str, checkpoint_path: str, device: str = "cuda"):
        raise NotImplementedError("D3: implement the DEIM-D-FINE adapter")

    def predict(self, tiles: np.ndarray) -> list[Detections]:
        raise NotImplementedError
