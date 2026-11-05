"""Convert each dataset to COCO JSON with one class ("person") plus metadata. Milestone D1.

Per image, keep metadata where available: dataset, flight/sequence id (for splitting),
altitude, modality (visible/thermal), condition (forest/open/snow, day/night), and
per box the original pose class (SARD) for recall-by-pose.

Datasets: WiSARD (visible + thermal), SARD (+ Corr), KIOS Small Object Aerial.

`file_name` is relative to the raw-data root (`data/raw/`), e.g. `kios/Images/Test/x.jpg`,
so splits that combine datasets need a single image folder.

Usage:
    python -m detection.data.convert kios            # data/raw/kios → data/coco/kios.json
    python -m detection.data.convert kios --src data/raw/kios --out data/coco
"""
import xml.etree.ElementTree as ET
from abc import ABC, abstractmethod
from pydantic import BaseModel, Field, field_validator, model_validator
from typing import Literal
import os

from PIL import Image as PILImage   # aliased: `Image` is our pydantic model below

class Image(BaseModel):
    id: int
    file_name: str
    width: int
    height: int
    dataset: str
    group: str | None = None
    split_orig: Literal["train", "valid", "test"] | None = None
    modality: Literal["visible", "thermal"]

class Annotation(BaseModel):
    id: int
    image_id: int
    category_id: int = 1
    bbox: list[float] = Field( min_length=4, max_length=4) # [x, y, w, h] in pixels
    area: float | None = None
    iscrowd: Literal[0, 1] = 0
    pose: str | None = None

    @field_validator("bbox")
    @classmethod
    def positive_size(cls, v: list[float]) -> list[float]:
        x, y, w, h = v
        if x < 0 or y < 0 or w <= 0 or h <= 0:
            raise ValueError(f"invalid bbox {v}")
        return v

class Category(BaseModel):
    id: int
    name: str

class CocoDataset(BaseModel):
    images: list[Image]
    annotations: list[Annotation]
    categories: list[Category]

    @model_validator(mode="after")
    def check_consistency(self) -> "CocoDataset":
        images = {img.id: img for img in self.images}
        if len(images) != len(self.images):
            raise ValueError("duplicate image ids")
        if len({img.file_name for img in self.images}) != len(self.images):
            raise ValueError("duplicate file names")
        for a in self.annotations:
            img = images.get(a.image_id)
            if img is None:
                raise ValueError(f"annotation {a.id}: unknown image_id {a.image_id}")
            x, y, w, h = a.bbox
            if x + w > img.width + 0.5 or y + h > img.height + 0.5:   # tolerate rounding
                raise ValueError(f"annotation {a.id}: bbox {a.bbox} outside {img.file_name}")
        return self


class ConvertDataset(ABC):

    def __init__(self):
        self.images = []
        self.annotations = []
        self.categories = [Category(id=1, name="person")]

    @abstractmethod
    def convert_to_coco(self, src_dir, out_json_dir):
        """implement the conversion function"""

class ConvertKios(ConvertDataset):
    """KIOS Small Object Aerial Person Detection (Zenodo 7740081).

    The dataset's own COCO files and the <filename> tags in its VOC files are broken
    (one file name repeated for every image), so image names come from the VOC XML
    file names, which match the images one-to-one.

    The XML <size> is also wrong for the `ppl*` groups (397 images): it says 1920×1080 but
    the images are 2530×1424 or 3840×2160, and the boxes were drawn on a 1920×1080 copy.
    So the real size is read from the image and boxes are scaled by real / XML size
    (checked visually: unscaled boxes land on empty grass, scaled ones on people).
    """

    def __init__(self):
        super().__init__()

    @staticmethod
    def group_of(stem: str) -> str:
        """Source video/location from the file name, used to split without leakage.

        `0_people_0007_3645` → `people_0007`, `1_peoplepegia_1125` → `peoplepegia`,
        `1001_ppl_2_01301_crop` → `ppl_2`, `1001_ppl_00751_crop` → `ppl`.
        """
        parts = stem.split("_", 1)[1].removesuffix("_crop").split("_")
        return "_".join(parts[:-1]) if len(parts) > 1 else parts[0]

    def convert_to_coco(self, src_dir, out_json_dir) -> None:
        self.images, self.annotations = [], []  # safe to call twice on one instance

        image_folder = os.path.join(src_dir, "Images")
        annot_folder = os.path.join(src_dir, "Annotations", "VOC")
        dataset_dir = os.path.basename(os.path.normpath(src_dir))  # "kios"

        image_id = 0
        annot_id = 0

        for split_orig in ["Test", "Train", "Valid"]:

            xml_folder_path = os.path.join(annot_folder, split_orig)
            img_folder_path = os.path.join(image_folder, split_orig)
            xml_paths = sorted(file for file in os.listdir(xml_folder_path) if file.endswith(".xml"))
            img_paths = {file for file in os.listdir(img_folder_path) if file.endswith(".jpg")}


            for picture in xml_paths:
                with open(os.path.join(xml_folder_path, picture), mode="r", encoding="utf-8") as file:
                    xml_text = file.read()
                    root = ET.fromstring(xml_text)           # or ET.parse(path).getroot()
                    file_name = picture.replace(".xml", ".jpg")

                    if file_name not in img_paths:
                        raise FileNotFoundError(f"Image {file_name} from {os.path.join(xml_folder_path, picture)} not found in {img_folder_path}")

                    xml_w = int(root.findtext("size/width"))
                    xml_h = int(root.findtext("size/height"))
                    with PILImage.open(os.path.join(img_folder_path, file_name)) as im:   # reads the header only
                        width, height = im.size
                    sx, sy = width / xml_w, height / xml_h                # 1.0 except for the ppl* groups
                    for obj in root.iter("object"):
                        b = obj.find("bndbox")
                        xmin, ymin = float(b.findtext("xmin")) * sx, float(b.findtext("ymin")) * sy
                        xmax, ymax = float(b.findtext("xmax")) * sx, float(b.findtext("ymax")) * sy
                        bbox = [round(v, 2) for v in (xmin, ymin, xmax - xmin, ymax - ymin)]   # → COCO [x, y, w, h]

                        area = bbox[2] * bbox[3]

                        if area <= 0:
                            raise ValueError(f"invalid bbox {bbox} in {file_name}")
    
                        annot_check = Annotation(id=annot_id, image_id=image_id, bbox=bbox, iscrowd=0, area=area)
                        self.annotations.append(annot_check)
                        annot_id += 1

                    rel_path = f"{dataset_dir}/Images/{split_orig}/{file_name}"
                    img_check = Image(id=image_id, file_name=rel_path, width=width, height=height, dataset="kios",
                                      group=self.group_of(os.path.splitext(file_name)[0]),
                                      split_orig=split_orig.lower(), modality="visible")
                    self.images.append(img_check)
                    image_id += 1

        
        dataset = CocoDataset(images=self.images, annotations=self.annotations, categories=self.categories)
        dataset_json = dataset.model_dump_json(indent=4)
        os.makedirs(out_json_dir, exist_ok=True)
        with open(os.path.join(out_json_dir, "kios.json"), "w", encoding="utf-8") as f:
            f.write(dataset_json)


CONVERTERS: dict[str, type[ConvertDataset]] = {
    "kios": ConvertKios,
}


def main() -> None:
    import sys
    sys.stdout.reconfigure(errors="replace")   # Windows console (cp1252) cannot print → × ≥
    import argparse

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dataset", choices=sorted(CONVERTERS))
    p.add_argument("--src", help="raw dataset folder (default: data/raw/<dataset>)")
    p.add_argument("--out", default="data/coco", help="folder for <dataset>.json")
    args = p.parse_args()
    src = args.src or os.path.join("data", "raw", args.dataset)
    converter = CONVERTERS[args.dataset]()
    converter.convert_to_coco(src, args.out)
    print(f"{args.dataset}: {len(converter.images)} images, {len(converter.annotations)} boxes "
          f"-> {os.path.join(args.out, args.dataset + '.json')}")


if __name__ == "__main__":
    main()
