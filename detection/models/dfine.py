"""Adapter for D-FINE / DEIM models (official repo in third_party/DEIM). Milestone D3.

Loading follows `third_party/DEIM/tools/inference/torch_inf.py`: build the model from the
same YAML used for training, load the EMA weights, switch model and postprocessor to
deploy mode.
"""

import sys
from pathlib import Path

import numpy as np
import torch

from detection.models.base import Detections, Detector

DEIM_ROOT = Path(__file__).resolve().parents[2] / "third_party" / "DEIM"


class DFineDetector(Detector):
    """Wraps a DEIM-D-FINE checkpoint behind the `Detector` interface.

    Args:
        config_path: the DEIM training config (e.g. detection/configs/deim/deim_dfine_s_kios.yml).
        checkpoint_path: a checkpoint written by DEIM's train.py (best_stg1.pth, last.pth, ...).
        device: "cuda" or "cpu".
        person_label: class index of "person". Our datasets use category id 1 and DEIM
            runs without the COCO remap, so the label is 1.
    """

    input_size = 640

    def __init__(self, config_path: str, checkpoint_path: str, device: str = "cuda", person_label: int = 1):
        if str(DEIM_ROOT) not in sys.path:
            sys.path.insert(0, str(DEIM_ROOT))
        from engine.core import YAMLConfig

        cfg = YAMLConfig(str(config_path))
        if "HGNetv2" in cfg.yaml_cfg:
            cfg.yaml_cfg["HGNetv2"]["pretrained"] = False      # weights come from the checkpoint
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state = ckpt["ema"]["module"] if "ema" in ckpt else ckpt["model"]
        cfg.model.load_state_dict(state)

        self.device = torch.device(device)
        self.model = cfg.model.deploy().to(self.device).eval()
        self.postprocessor = cfg.postprocessor.deploy().to(self.device).eval()
        self.person_label = person_label

    @torch.inference_mode()
    def predict(self, tiles: np.ndarray) -> list[Detections]:
        if tiles.shape[1:3] != (self.input_size, self.input_size):
            raise ValueError(f"expected {self.input_size}x{self.input_size} tiles, got {tiles.shape[1:3]}")
        x = torch.from_numpy(tiles).to(self.device).permute(0, 3, 1, 2).float().div_(255)   # RGB, [0, 1], like training
        sizes = torch.tensor([[self.input_size, self.input_size]] * len(tiles), device=self.device)
        labels, boxes, scores = self.postprocessor(self.model(x), sizes)                  # boxes: xyxy tile pixels
        out = []
        for lab, box, score in zip(labels, boxes, scores):
            keep = lab == self.person_label
            out.append(Detections(box[keep].float().cpu().numpy(), score[keep].float().cpu().numpy()))
        return out
