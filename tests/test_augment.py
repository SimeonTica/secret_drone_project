import random

import torch
from PIL import Image
from torchvision import tv_tensors

from detection.augment import SmallSafeZoomOut


def sample(boxes, size=(640, 640), colour=(100, 150, 50)):
    img = Image.new("RGB", size, colour)
    b = tv_tensors.BoundingBoxes(torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
                                 format="XYXY", canvas_size=(size[1], size[0]))
    return img, {"boxes": b, "labels": torch.ones(len(b), dtype=torch.int64)}, "dataset"


def test_big_people_are_shrunk_and_boxes_follow():
    random.seed(0)
    t = SmallSafeZoomOut(p=1.0, max_ratio=1.6, min_person_px=24)
    img, target, ds = t(sample([[100, 100, 140, 180]]))          # 40 x 80 px person
    w, h = img.size
    assert w > 640 and h > 640 and w <= 1024 and h <= 1024
    assert ds == "dataset"
    box = target["boxes"][0]
    assert tuple(target["boxes"].canvas_size) == (h, w)
    assert torch.allclose(box[2:] - box[:2], torch.tensor([40.0, 80.0]))   # same size, shifted
    assert img.getpixel((0, 0)) == (100, 150, 50) and img.getpixel((w - 1, h - 1)) == (100, 150, 50)
    # after the final resize to 640 the person ends at >= 24 / 1.6 = 15 px
    scale = 640 / max(w, h)
    assert (40 * 80) ** 0.5 * scale >= 15


def test_tiles_with_small_people_are_left_alone():
    t = SmallSafeZoomOut(p=1.0, min_person_px=24)
    s = sample([[100, 100, 140, 180], [300, 300, 312, 312]])     # one 12-px person
    out = t(s)
    assert out is s


def test_empty_tiles_can_be_shrunk_and_p_is_respected():
    random.seed(1)
    img, target, _ = SmallSafeZoomOut(p=1.0)(sample([]))
    assert img.size[0] >= 640 and len(target["boxes"]) == 0
    s = sample([[0, 0, 100, 100]])
    assert SmallSafeZoomOut(p=0.0)(s) is s


def test_registered_with_deim():
    import sys, pathlib
    deim = pathlib.Path(__file__).resolve().parents[1] / "third_party" / "DEIM"
    sys.path.insert(0, str(deim))
    try:
        from engine.core import GLOBAL_CONFIG
        import engine.data.transforms  # noqa: F401
        assert "SmallSafeZoomOut" in GLOBAL_CONFIG and "NaturalColorJitter" in GLOBAL_CONFIG
    finally:
        sys.path.remove(str(deim))


def test_natural_color_jitter_keeps_boxes_and_never_swaps_channels():
    from detection.augment import NaturalColorJitter
    random.seed(0); torch.manual_seed(0)
    s = sample([[10, 10, 50, 50]], colour=(40, 160, 40))           # green grass
    img, target, _ = NaturalColorJitter(p=1.0)(s)
    r, g, b = img.getpixel((5, 5))
    assert g > r and g > b                                          # still green
    assert target is s[1]
