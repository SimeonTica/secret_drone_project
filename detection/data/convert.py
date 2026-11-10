"""Convert each dataset to COCO JSON with one class ("person") plus metadata. Milestone D1.

Per image, keep metadata where available: dataset, flight/sequence id (for splitting),
altitude, modality (visible/thermal), condition (forest/open/snow, day/night), and
per box the original pose class (SARD) for recall-by-pose.

Datasets: WiSARD (visible + thermal), SARD (+ Corr), KIOS Small Object Aerial, NOMAD, HERIDAL.

`file_name` is relative to the raw-data root (`data/raw/`), e.g. `kios/Images/Test/x.jpg`,
so splits that combine datasets need a single image folder.

Usage:
    python -m detection.data.convert kios            # data/raw/kios → data/coco/kios.json
    python -m detection.data.convert kios --src data/raw/kios --out data/coco
    python -m detection.data.convert wisard          # → data/coco/wisard_visible.json + wisard_thermal.json
    python -m detection.data.convert sard            # → data/coco/sard.json + sard_corr.json
    python -m detection.data.convert heridal         # → data/coco/heridal.json
    python -m detection.data.convert nomad           # → data/coco/nomad.json (downloaded frames only)
"""
import xml.etree.ElementTree as ET
from abc import ABC, abstractmethod
from pydantic import BaseModel, Field, field_validator, model_validator
from typing import Literal
import os
import re

from PIL import Image as PILImage

from detection.data.wisard_clean import keep_frame

class Image(BaseModel):
    id: int
    file_name: str
    width: int
    height: int
    dataset: str
    group: str | None = None
    split_orig: Literal["train", "valid", "test"] | None = None
    modality: Literal["visible", "thermal"]
    camera: str | None = None
    corruption: str | None = None       # SARD Corr: fog / frost / snow / motion_blur / mixed
    source: str | None = None           # SARD Corr: file_name of the clean frame it was made from
    altitude_m: float | None = None     # NOMAD: flight altitude
    season: str | None = None           # AIResQ: winter / spring / summer / autumn
    weather: str | None = None          # AIResQ: clear sky / sunny / cloudy / precipitation
    surface: str | None = None          # AIResQ: snow covered / snow free

class Annotation(BaseModel):
    id: int
    image_id: int
    category_id: int = 1
    bbox: list[float] = Field( min_length=4, max_length=4) # [x, y, w, h] in pixels
    area: float | None = None
    iscrowd: Literal[0, 1] = 0
    pose: str | None = None
    truncated: bool | None = None       # SARD: partly hidden or cut by the frame edge
    visibility: int | None = None       # NOMAD: % of the body visible (0-100, steps of 10)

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
    def convert_to_coco(self, src_dir, out_json_dir) -> list[tuple[str, int, int]]:
        """Convert and write the COCO file(s); return (path, images, annotations) per file."""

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
        return [(os.path.join(out_json_dir, "kios.json"), len(self.images), len(self.annotations))]

class ConvertWiSARD(ConvertDataset):
    """WiSARD v1 (UW Autonomous Flight Systems Lab), visible and thermal.

    Layout: one folder per flight, `<yymmdd>_<Location>_<Camera>_<VIS|IR>[_<n>]`, e.g.
    `210327_Airfield_FLIR_IR_1`, `200426_SkookumCreek_Mavic_Mini_VIS_0006`, `200717_Mission_FLIR_VIS`.
    Each image has a YOLO label file with the same name: `0 cx cy w h` per person, all
    normalised to the image size (x by width, y by height), centre-based.

    - group = LOCATION only: flights of the same place (other runs, other days, VIS and IR
      of the same flight) look alike, so they must land in the same split. The test set
      then measures "a place the model has never seen", like the Carpathians.
    - Labels are matched to images by exact name without the extension: FLIR thermal
      names contain dots (`...8-28-04 AM).mp4_00000.jpg`).
    - Images with an empty label file are kept with no annotations (valid empty frames).
    - Frames without trustworthy labels are skipped (wisard_clean.keep_frame): images without
      a label file, folders that were never labelled although people are in them, and the
      unlabelled tail of folders whose labelling stopped part-way. Until 2026-11-10 these
      were kept as empty frames, i.e. people were trained as background and scored as false alarms.
    - Image size is read from each image: sizes vary from 640×512 (thermal) to 4096×2160.
    - Visible and thermal go to separate files (`wisard_visible.json`, `wisard_thermal.json`):
      they are trained as separate models.
    """

    IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
    FOLDER_RE = re.compile(r"^(?P<date>\d{6})_(?P<location>[^_]+)_(?P<camera>.+)_(?P<band>VIS|IR)(?:_(?P<run>\d+))?$")
    MODALITY = {"VIS": "visible", "IR": "thermal"}

    def __init__(self):
        super().__init__()
        self.report: dict[str, dict] = {}          # per folder: counts and count.txt check

    @classmethod
    def parse_folder(cls, name: str) -> dict:
        """`210327_Airfield_FLIR_IR_1` → {date, group: "Airfield", camera: "FLIR", modality: "thermal"}."""
        m = cls.FOLDER_RE.match(name)
        if m is None:
            raise ValueError(f"unexpected WiSARD folder name: {name!r}")
        return {"date": m["date"], "group": m["location"], "camera": m["camera"],
                "modality": cls.MODALITY[m["band"]]}

    @staticmethod
    def yolo_to_coco(cx: float, cy: float, w: float, h: float, width: int, height: int) -> list[float] | None:
        """Normalised YOLO centre box → COCO [x, y, w, h] in pixels, clipped to the image.

        Returns None if nothing of the box is left inside the image.
        """
        w_px, h_px = w * width, h * height
        x, y = cx * width - w_px / 2, cy * height - h_px / 2
        x1, y1 = max(0.0, x), max(0.0, y)
        x2, y2 = min(float(width), x + w_px), min(float(height), y + h_px)
        if x2 - x1 <= 0 or y2 - y1 <= 0:
            return None
        return [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)]

    @staticmethod
    def read_labels(path: str) -> list[tuple[float, float, float, float]]:
        """YOLO lines `0 cx cy w h`; empty lines skipped; anything else is an error."""
        boxes = []
        with open(path, encoding="utf-8") as f:
            for n, line in enumerate(f.read().splitlines(), start=1):
                parts = line.split()
                if not parts:
                    continue
                if len(parts) != 5:
                    raise ValueError(f"{path}:{n}: expected 5 values, got {line!r}")
                if parts[0] != "0":
                    raise ValueError(f"{path}:{n}: unexpected class {parts[0]!r} (WiSARD has only 0 = human)")
                boxes.append(tuple(float(v) for v in parts[1:]))
        return boxes

    def convert_to_coco(self, src_dir, out_json_dir) -> list[tuple[str, int, int]]:
        self.images, self.annotations, self.report = [], [], {}
        dataset_dir = os.path.basename(os.path.normpath(src_dir))      # "wisard"
        per_modality = {m: {"images": [], "annotations": []} for m in self.MODALITY.values()}

        folders = sorted(d for d in os.listdir(src_dir) if os.path.isdir(os.path.join(src_dir, d)))
        for folder in folders:
            meta = self.parse_folder(folder)
            folder_path = os.path.join(src_dir, folder)
            files = os.listdir(folder_path)
            images = {os.path.splitext(f)[0]: f for f in files if os.path.splitext(f)[1].lower() in self.IMAGE_EXTS}
            labels = {os.path.splitext(f)[0]: f for f in files
                      if os.path.splitext(f)[1].lower() == ".txt" and f != "count.txt"}
            orphans = sorted(set(labels) - set(images))
            if orphans:
                raise FileNotFoundError(f"{folder}: {len(orphans)} label files without an image, e.g. {orphans[0]}.txt")

            out = per_modality[meta["modality"]]
            n_people = n_unlabelled = n_clipped_away = 0
            raw_root = os.path.dirname(os.path.normpath(src_dir))
            n_dropped = 0
            for stem in sorted(images):
                if stem not in labels:
                    n_unlabelled += 1
                if not keep_frame(f"{dataset_dir}/{folder}/{images[stem]}", raw_root):
                    n_dropped += 1                                         # no trustworthy labels
                    continue
                image_path = os.path.join(folder_path, images[stem])
                with PILImage.open(image_path) as im:                     # header only
                    width, height = im.size
                image_id = len(out["images"])

                boxes = self.read_labels(os.path.join(folder_path, labels[stem]))
                for cx, cy, w, h in boxes:
                    bbox = self.yolo_to_coco(cx, cy, w, h, width, height)
                    if bbox is None:
                        n_clipped_away += 1
                        continue
                    out["annotations"].append(Annotation(id=len(out["annotations"]), image_id=image_id, bbox=bbox,
                                                         area=round(bbox[2] * bbox[3], 2)))
                n_people += len(boxes)

                out["images"].append(Image(id=image_id, file_name=f"{dataset_dir}/{folder}/{images[stem]}",
                                           width=width, height=height, dataset="wisard", group=meta["group"],
                                           modality=meta["modality"], camera=meta["camera"]))

            self.report[folder] = {"images": len(images), "people": n_people, "without_label_file": n_unlabelled, "dropped": n_dropped,
                                   "boxes_outside_image": n_clipped_away,
                                   "count_txt": self._read_count(os.path.join(folder_path, "count.txt"))}

        os.makedirs(out_json_dir, exist_ok=True)
        written = []
        for modality, out in per_modality.items():
            if not out["images"]:
                continue
            dataset = CocoDataset(images=out["images"], annotations=out["annotations"], categories=self.categories)
            path = os.path.join(out_json_dir, f"wisard_{modality}.json")
            with open(path, "w", encoding="utf-8") as f:
                f.write(dataset.model_dump_json(indent=4))
            self.images += out["images"]
            self.annotations += out["annotations"]
            written.append((path, len(out["images"]), len(out["annotations"])))
        return written

    @staticmethod
    def _read_count(path: str) -> dict | None:
        """count.txt: 'Number of humans: N / number of images: M' → {"people": N, "images": M}."""
        if not os.path.exists(path):
            return None
        with open(path, encoding="utf-8") as f:
            nums = [int(n) for n in re.findall(r"\d+", f.read())]
        return {"people": nums[0], "images": nums[1]} if len(nums) >= 2 else None

    def count_mismatches(self) -> dict[str, dict]:
        """Folders where our counts differ from the dataset's own count.txt."""
        return {k: v for k, v in self.report.items()
                if v["count_txt"] and (v["count_txt"]["people"], v["count_txt"]["images"]) != (v["people"], v["images"])}


class ConvertSard(ConvertDataset):
    """SARD (Univ. of Rijeka, IEEE DataPort) plus its Corr extension.

    Layout:
      SARD/gss<N>.jpg + gss<N>.xml     1,981 frames (1920×1080), Pascal VOC, every frame has people
      Corr/train_corr/<NNNN>.jpg       mixed corruptions, labels in Corr/train_labels.csv
      Corr/{fog,frost,snow,motion_blur}/<NNNN>.jpg   the same 714 frames per corruption,
                                       labels in Corr/val_labels.csv

    - Pose comes from the VOC <name> (stands, laying_down, Walking, seated, Running,
      not_defined), normalised to standing / lying / walking / sitting / running / not_defined.
      <truncated> is kept: partly hidden people (rocks, benches, branches) or cut by the edge.
    - group = SCENE, from the frame number (SCENES). The frames come from ~35 min of footage
      over one site, sampled seconds apart; the drone pans continuously between some scenes,
      so a few frames at a boundary look alike. Cuts are placed where the view changes most.
    - Corr images are re-numbered SARD frames: each is matched to its clean frame by its exact
      set of boxes (all match, uniquely), and takes that frame's group, poses and flags, so a
      corrupted copy never lands in a different split from its original. Corr's own
      train/val (odd/even frames) is a frame-by-frame split and is ignored.
    - Clean frames go to `sard.json`; Corr to `sard_corr.json` (optional: `train_corr` as extra
      training data, the four single-corruption folders as a robustness test).
    - `train_labels.csv` lists 141 images missing from `train_corr/`; they are skipped (reported).
    """

    # (first frame number, scene); each scene runs until the next one starts
    SCENES = [(1, "quarry"), (288, "meadow_pond"), (1108, "forest_road"), (1337, "hillside")]
    POSES = {"stands": "standing", "standing": "standing", "laying_down": "lying", "lying": "lying",
             "walking": "walking", "seated": "sitting", "sitting": "sitting", "running": "running",
             "not_defined": "not_defined", "not-defined": "not_defined"}
    CORR_FOLDERS = {"train_corr": ("train_labels.csv", "mixed"), "fog": ("val_labels.csv", "fog"),
                    "frost": ("val_labels.csv", "frost"), "snow": ("val_labels.csv", "snow"),
                    "motion_blur": ("val_labels.csv", "motion_blur")}

    def __init__(self):
        super().__init__()
        self.report: dict[str, dict] = {}

    @classmethod
    def scene_of(cls, frame: int) -> str:
        if frame < cls.SCENES[0][0]:
            raise ValueError(f"frame number {frame} before the first scene")
        return [name for start, name in cls.SCENES if frame >= start][-1]

    @classmethod
    def pose_of(cls, name: str) -> str:
        pose = cls.POSES.get(name.strip().lower())
        if pose is None:
            raise ValueError(f"unknown SARD class {name!r}")
        return pose

    @staticmethod
    def frame_number(stem: str) -> int:
        m = re.fullmatch(r"gss(\d+)", stem)
        if m is None:
            raise ValueError(f"unexpected SARD file name: {stem!r}")
        return int(m[1])

    @staticmethod
    def box_key(boxes) -> tuple:
        """Order-independent key of a frame's boxes (pixel xyxy), to match Corr images to frames."""
        return tuple(sorted(tuple(int(round(v)) for v in b) for b in boxes))

    def convert_to_coco(self, src_dir, out_json_dir) -> list[tuple[str, int, int]]:
        import csv
        from collections import defaultdict

        self.images, self.annotations, self.report = [], [], {}
        dataset_dir = os.path.basename(os.path.normpath(src_dir))      # "sard"
        sard_dir = os.path.join(src_dir, "SARD")

        # 1. clean frames
        frames = {}            # file_name → {"image": Image kwargs, "objects": [(xyxy, pose, truncated)]}
        files = os.listdir(sard_dir)
        jpgs = {os.path.splitext(f)[0] for f in files if f.lower().endswith(".jpg")}
        xmls = sorted((os.path.splitext(f)[0] for f in files if f.lower().endswith(".xml")),
                      key=self.frame_number)
        if set(xmls) - jpgs:
            raise FileNotFoundError(f"SARD labels without an image: {sorted(set(xmls) - jpgs)[:5]}")
        # every labelled SARD frame has people, so a missing label means "not annotated", not
        # "empty": such images are skipped (gss806 and gss1128 in the downloaded copy)
        unlabelled = sorted(jpgs - set(xmls), key=self.frame_number)
        for stem in xmls:
            root = ET.parse(os.path.join(sard_dir, stem + ".xml")).getroot()
            with PILImage.open(os.path.join(sard_dir, stem + ".jpg")) as im:
                width, height = im.size
            if (width, height) != (int(root.findtext("size/width")), int(root.findtext("size/height"))):
                raise ValueError(f"{stem}: XML size differs from the image size {width}x{height}")
            objects = []
            for obj in root.iter("object"):
                b = obj.find("bndbox")
                xyxy = [float(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")]
                objects.append((xyxy, self.pose_of(obj.findtext("name")), obj.findtext("truncated") == "1"))
            file_name = f"{dataset_dir}/SARD/{stem}.jpg"
            frames[file_name] = {"image": dict(file_name=file_name, width=width, height=height, dataset="sard",
                                               group=self.scene_of(self.frame_number(stem)), modality="visible"),
                                 "objects": objects}

        # 2. Corr images → their clean frame, by exact box set
        by_boxes = defaultdict(list)
        for file_name, f in frames.items():
            by_boxes[self.box_key(o[0] for o in f["objects"])].append(file_name)
        corr = []              # (Image kwargs, source frame file_name)
        for folder, (csv_name, corruption) in self.CORR_FOLDERS.items():
            folder_path = os.path.join(src_dir, "Corr", folder)
            if not os.path.isdir(folder_path):
                continue
            rows = defaultdict(list)
            with open(os.path.join(src_dir, "Corr", csv_name), encoding="utf-8", newline="") as fh:
                for r in csv.DictReader(fh):
                    rows[r["filename"]].append([float(r[k]) for k in ("xmin", "ymin", "xmax", "ymax")])
            present = set(os.listdir(folder_path))
            unlisted = sorted(present - set(rows))
            if unlisted:
                raise ValueError(f"Corr/{folder}: {len(unlisted)} images not in {csv_name}, e.g. {unlisted[0]}")
            missing = 0
            for name in sorted(rows):
                if name not in present:
                    missing += 1
                    continue
                sources = by_boxes.get(self.box_key(rows[name]), [])
                if len(sources) != 1:
                    raise ValueError(f"Corr/{folder}/{name}: matches {len(sources)} SARD frames (expected 1)")
                src = frames[sources[0]]["image"]
                corr.append((dict(src, file_name=f"{dataset_dir}/Corr/{folder}/{name}", corruption=corruption,
                                  source=src["file_name"]), sources[0]))
            self.report[f"Corr/{folder}"] = {"images": len(rows) - missing, "missing_files": missing}

        # 3. write
        os.makedirs(out_json_dir, exist_ok=True)
        written = []
        for out_name, items in [("sard.json", [(f["image"], fn) for fn, f in frames.items()]),
                                ("sard_corr.json", corr)]:
            if not items:
                continue
            images, annotations = [], []
            for image_kwargs, source in items:
                image_id = len(images)
                images.append(Image(id=image_id, **image_kwargs))
                for (x1, y1, x2, y2), pose, truncated in frames[source]["objects"]:
                    bbox = [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)]
                    annotations.append(Annotation(id=len(annotations), image_id=image_id, bbox=bbox,
                                                  area=round(bbox[2] * bbox[3], 2), pose=pose, truncated=truncated))
            dataset = CocoDataset(images=images, annotations=annotations, categories=self.categories)
            path = os.path.join(out_json_dir, out_name)
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(dataset.model_dump_json(indent=4))
            self.images += images
            self.annotations += annotations
            written.append((path, len(images), len(annotations)))
        self.report["SARD"] = {"images": len(frames), "skipped_without_label": unlabelled, "scenes": dict(sorted(
            {g: sum(f["image"]["group"] == g for f in frames.values()) for _, g in self.SCENES}.items()))}
        return written


class ConvertNomad(ConvertDataset):
    """NOMAD (Bernal et al., WACV 2024; CC BY 4.0, github.com/ArtRuss/NOMAD).

    Layout (only a thinned subset is downloaded, see scripts/download_nomad.py):
      annotations/annotations.json   Detectron2-style list, one entry per annotated frame:
                                     {file_name, width, height, annotations: [{bbox (XYWH abs,
                                     bbox_mode 1), visibility "0".."100"}]}
      annotations/metadata.json      per actor: location, weather, camera, demographics
      images/<Actor>/<Actor>_a<alt>/<Actor>_a<alt>_f<frame>.jpg   5472×3078 video frames

    - 100 actors, each filmed at 10/30/50/70/90 m (`_a<alt>`), walking → hiding → lying.
      Usually one person per frame; median person 158 px at 10 m down to 21 px at 90 m.
    - group = LOCATION of the actor (metadata `environmental.location`): Paintball, School,
      Forest, Lake, Golf Course, Farm, Quarry, Field. "School (Nature)" is merged into
      "School" (same campus), so a place never lands in two splits.
    - Only frames present on disk are converted (the download is a subset).
    - Size is read from each image and checked against the annotation file; boxes are
      clipped to the image.
    """

    FILE_RE = re.compile(r"^(?P<actor>Actor(?P<num>\d+))_a(?P<alt>\d+)_f\d+\.jpg$")

    def __init__(self):
        super().__init__()
        self.report: dict[str, int] = {}

    @staticmethod
    def location_group(location: str) -> str:
        loc = location.strip()
        if loc.startswith("School"):
            loc = "School"
        return loc.replace(" ", "")

    def convert_to_coco(self, src_dir, out_json_dir) -> list[tuple[str, int, int]]:
        import json
        self.images, self.annotations = [], []
        dataset_dir = os.path.basename(os.path.normpath(src_dir))      # "nomad"
        with open(os.path.join(src_dir, "annotations", "annotations.json"), encoding="utf-8") as f:
            entries = json.load(f)
        with open(os.path.join(src_dir, "annotations", "metadata.json"), encoding="utf-8") as f:
            actors = {a["id"]: a for a in json.load(f)}

        missing = clipped = size_mismatch = 0
        for e in sorted(entries, key=lambda e: e["file_name"]):
            m = self.FILE_RE.match(e["file_name"])
            if m is None:
                raise ValueError(f"unexpected NOMAD file name: {e['file_name']!r}")
            seq = e["file_name"].rsplit("_f", 1)[0]
            rel = f"images/{m['actor']}/{seq}/{e['file_name']}"
            path = os.path.join(src_dir, rel)
            if not os.path.exists(path):
                missing += 1
                continue
            with PILImage.open(path) as im:
                width, height = im.size
            if (width, height) != (e["width"], e["height"]):
                size_mismatch += 1
            sx, sy = width / e["width"], height / e["height"]
            image_id = len(self.images)
            for a in e["annotations"]:
                if a.get("bbox_mode", 1) != 1:
                    raise ValueError(f"{e['file_name']}: unexpected bbox_mode {a.get('bbox_mode')}")
                x, y, w, h = a["bbox"]
                x1, y1 = max(0.0, x * sx), max(0.0, y * sy)
                x2, y2 = min(float(width), (x + w) * sx), min(float(height), (y + h) * sy)
                if x2 - x1 <= 0 or y2 - y1 <= 0:
                    clipped += 1
                    continue
                bbox = [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)]
                self.annotations.append(Annotation(id=len(self.annotations), image_id=image_id, bbox=bbox,
                                                   area=round(bbox[2] * bbox[3], 2),
                                                   visibility=int(a["visibility"]) if a.get("visibility") not in (None, "") else None))
            actor = actors[int(m["num"])]
            self.images.append(Image(id=image_id, file_name=f"{dataset_dir}/{rel}", width=width, height=height,
                                     dataset="nomad", group=self.location_group(actor["environmental"]["location"]),
                                     modality="visible", altitude_m=float(m["alt"])))

        self.report = {"frames_not_downloaded": missing, "boxes_outside_image": clipped,
                       "size_differs_from_annotation": size_mismatch}
        dataset = CocoDataset(images=self.images, annotations=self.annotations, categories=self.categories)
        os.makedirs(out_json_dir, exist_ok=True)
        path = os.path.join(out_json_dir, "nomad.json")
        with open(path, "w", encoding="utf-8") as f:
            f.write(dataset.model_dump_json(indent=4))
        return [(path, len(self.images), len(self.annotations))]


class ConvertHeridal(ConvertDataset):
    """HERIDAL (Božić-Štulić et al., Univ. of Split), Aalto keras-retinanet VOC version
    (Zenodo 5662351, CC BY 3.0).

    Layout: Annotations/<split>_<LOC>_<NNNN>.xml (Pascal VOC, class "person") and
    JPEGImages/<same>.jpg, 4000×3000 still photos (Canon PowerShot S110) from drone flights over
    Croatian / Bosnian wilderness.

    - group = location code from the file name (17: BLI, BRA, BRK, BRS, CAB, CAP, GRO, MED, MOB,
      SB, TRS, ZRI, BLA, GOR, JAS, RAK, VRD). Photos of one flight overlap, so a location must
      stay in one split. The original train/test split shares locations; it is kept only as
      split_orig.
    - XML files without objects are real empty photos (603) and are kept as negatives.
      Images without any XML file (37) are skipped: unknown whether anyone is in them; so are
      the 3 XML files without an image.
    - Image size is read from each image; boxes are scaled if the XML <size> differs and
      clipped to the image.
    """

    NAME_RE = re.compile(r"^(?P<split>train|test)_(?P<loc>[A-Z]+)_(?P<num>\d+)$")

    def __init__(self):
        super().__init__()
        self.report: dict[str, int] = {}

    def convert_to_coco(self, src_dir, out_json_dir) -> list[tuple[str, int, int]]:
        self.images, self.annotations = [], []
        dataset_dir = os.path.basename(os.path.normpath(src_dir))      # "heridal"
        ann_dir, img_dir = os.path.join(src_dir, "Annotations"), os.path.join(src_dir, "JPEGImages")
        jpgs = {os.path.splitext(f)[0]: f for f in os.listdir(img_dir) if f.lower().endswith(".jpg")}
        xmls = sorted(os.path.splitext(f)[0] for f in os.listdir(ann_dir) if f.endswith(".xml"))
        missing_img = [x for x in xmls if x not in jpgs]     # 3 in the Zenodo release (e.g. test_GRO_0005)
        xmls = [x for x in xmls if x in jpgs]

        clipped = 0
        for stem in xmls:
            m = self.NAME_RE.match(stem)
            if m is None:
                raise ValueError(f"unexpected HERIDAL file name: {stem!r}")
            root = ET.parse(os.path.join(ann_dir, stem + ".xml")).getroot()
            with PILImage.open(os.path.join(img_dir, jpgs[stem])) as im:
                width, height = im.size
            xml_w = int(root.findtext("size/width") or width) or width
            xml_h = int(root.findtext("size/height") or height) or height
            sx, sy = width / xml_w, height / xml_h
            image_id = len(self.images)
            for obj in root.iter("object"):
                if obj.findtext("name", "").strip().lower() != "person":
                    raise ValueError(f"{stem}: unexpected class {obj.findtext('name')!r}")
                b = obj.find("bndbox")
                x1, y1 = max(0.0, float(b.findtext("xmin")) * sx), max(0.0, float(b.findtext("ymin")) * sy)
                x2, y2 = min(float(width), float(b.findtext("xmax")) * sx), min(float(height), float(b.findtext("ymax")) * sy)
                if x2 - x1 <= 0 or y2 - y1 <= 0:
                    clipped += 1
                    continue
                bbox = [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)]
                self.annotations.append(Annotation(id=len(self.annotations), image_id=image_id, bbox=bbox,
                                                   area=round(bbox[2] * bbox[3], 2)))
            self.images.append(Image(id=image_id, file_name=f"{dataset_dir}/JPEGImages/{jpgs[stem]}",
                                     width=width, height=height, dataset="heridal", group=m["loc"],
                                     split_orig=m["split"], modality="visible"))

        self.report = {"images_without_xml_skipped": len(set(jpgs) - set(xmls)),
                       "xml_without_image_skipped": len(missing_img), "boxes_outside_image": clipped,
                       "empty_photos": len(self.images) - len({a.image_id for a in self.annotations})}
        dataset = CocoDataset(images=self.images, annotations=self.annotations, categories=self.categories)
        os.makedirs(out_json_dir, exist_ok=True)
        path = os.path.join(out_json_dir, "heridal.json")
        with open(path, "w", encoding="utf-8") as f:
            f.write(dataset.model_dump_json(indent=4))
        return [(path, len(self.images), len(self.annotations))]


class ConvertAiresq(ConvertDataset):
    """AIResQ (Büttner et al., Zenodo 19677785): thermal drone images of people in the Bavarian
    and Tyrolean Alps, all seasons. Zenodo says CC BY 4.0, but its terms say "civilian and
    non-military research purposes only": ask the authors before commercial use.

    Layout (the zip's AIResQ/ folder): images/<name>.png (8-bit grayscale, 2048×1536 or
    1024×768), labels/<name>.txt (YOLO), labels.json (COCO, same boxes) and metadata.json
    {"MM-DD": {"filenames": [...], "location", "weather", "surface", "season"}}.

    - Boxes come from labels.json (checked: same counts as the YOLO files), clipped to the image.
    - group = location (17; several recording days share one, e.g. Reutte (Skywalk) in April and
      November), because images of one place look alike whatever the day.
    - season / weather / surface are kept per image for recall by condition
      ("percipitation" in the metadata is spelled correctly here).
    - Empty images (2,798) are real negatives and are kept.
    """

    def __init__(self):
        super().__init__()
        self.report: dict[str, int] = {}

    @staticmethod
    def location_group(location: str) -> str:
        """'Oberstdorf (Kemptener Huette)' -> 'Oberstdorf_KemptenerHuette'."""
        m = re.match(r"^(?P<town>[^(]+?)\s*(?:\((?P<site>[^)]*)\))?$", location.strip())
        town = re.sub(r"[^A-Za-z0-9]", "", m["town"])
        site = re.sub(r"[^A-Za-z0-9]", "", m["site"] or "")
        return f"{town}_{site}" if site else town

    def convert_to_coco(self, src_dir, out_json_dir) -> list[tuple[str, int, int]]:
        import json
        self.images, self.annotations = [], []
        root = src_dir if os.path.exists(os.path.join(src_dir, "labels.json")) else os.path.join(src_dir, "AIResQ")
        rel_root = os.path.relpath(root, os.path.dirname(os.path.normpath(src_dir))).replace(os.sep, "/")  # "airesq/AIResQ"
        with open(os.path.join(root, "labels.json"), encoding="utf-8") as f:
            coco = json.load(f)
        with open(os.path.join(root, "metadata.json"), encoding="utf-8") as f:
            meta = json.load(f)
        info = {}
        for day in meta.values():
            extra = {"group": self.location_group(day["location"]), "season": day.get("season"),
                     "weather": (day.get("weather") or "").replace("percipitation", "precipitation") or None,
                     "surface": day.get("surface")}
            for name in day["filenames"]:
                info[name] = extra
        missing_meta = [i["file_name"] for i in coco["images"] if i["file_name"] not in info]
        if missing_meta:
            raise ValueError(f"{len(missing_meta)} AIResQ images without metadata, e.g. {missing_meta[:3]}")

        boxes: dict[int, list] = {}
        for a in coco["annotations"]:
            boxes.setdefault(a["image_id"], []).append(a["bbox"])
        clipped = missing_files = 0
        for src in sorted(coco["images"], key=lambda i: i["file_name"]):
            path = os.path.join(root, "images", src["file_name"])
            if not os.path.exists(path):
                missing_files += 1
                continue
            width, height = src["width"], src["height"]
            image_id = len(self.images)
            for x, y, w, h in boxes.get(src["id"], []):
                x1, y1 = max(0.0, x), max(0.0, y)
                x2, y2 = min(float(width), x + w), min(float(height), y + h)
                if x2 - x1 <= 0 or y2 - y1 <= 0:
                    clipped += 1
                    continue
                bbox = [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)]
                self.annotations.append(Annotation(id=len(self.annotations), image_id=image_id, bbox=bbox,
                                                   area=round(bbox[2] * bbox[3], 2)))
            self.images.append(Image(id=image_id, file_name=f"{rel_root}/images/{src['file_name']}",
                                     width=width, height=height, dataset="airesq", modality="thermal",
                                     **info[src["file_name"]]))

        self.report = {"images_missing_on_disk": missing_files, "boxes_outside_image": clipped,
                       "empty_images": len(self.images) - len({a.image_id for a in self.annotations}),
                       "locations": len({i.group for i in self.images})}
        dataset = CocoDataset(images=self.images, annotations=self.annotations, categories=self.categories)
        os.makedirs(out_json_dir, exist_ok=True)
        path = os.path.join(out_json_dir, "airesq.json")
        with open(path, "w", encoding="utf-8") as f:
            f.write(dataset.model_dump_json(indent=4, exclude_none=True))
        return [(path, len(self.images), len(self.annotations))]


class ConvertAiresqBenchmark(ConvertDataset):
    """AIResQ benchmark (Zenodo 17405074): 1,988 thermal frames from real SAR operations (DJI
    thermal cameras, 640×512 or 1280×1024 JPGs), YOLO labels (class 0 = person).
    **Test only**: never split or trained on. Layout: Benchmark/images/*.JPG, Benchmark/labels/*.txt.
    group = recording date from DJI_<YYYYMMDDhhmmss>_..., "unknown" for the old DJI_<NNNN> names.
    Images without a label file are skipped (unknown content); empty label files are negatives.
    """

    DATE_RE = re.compile(r"^DJI_(?P<date>\d{8})\d{6}_")

    def __init__(self):
        super().__init__()
        self.report: dict[str, int] = {}

    def convert_to_coco(self, src_dir, out_json_dir) -> list[tuple[str, int, int]]:
        self.images, self.annotations = [], []
        root = os.path.join(src_dir, "Benchmark")
        rel = os.path.relpath(root, os.path.dirname(os.path.normpath(src_dir))).replace(os.sep, "/")
        img_dir, lab_dir = os.path.join(root, "images"), os.path.join(root, "labels")
        no_label = clipped = 0
        for name in sorted(os.listdir(img_dir)):
            stem, ext = os.path.splitext(name)
            if ext.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            lab = os.path.join(lab_dir, stem + ".txt")
            if not os.path.exists(lab):
                no_label += 1
                continue
            with PILImage.open(os.path.join(img_dir, name)) as im:
                width, height = im.size
            m = self.DATE_RE.match(name)
            image_id = len(self.images)
            with open(lab, encoding="utf-8") as f:
                rows = [r.split() for r in f if r.strip()]
            for r in rows:
                if r[0] != "0":
                    raise ValueError(f"{name}: unexpected class {r[0]}")
                cx, cy, w, h = (float(v) for v in r[1:5])
                x1, y1 = max(0.0, (cx - w / 2) * width), max(0.0, (cy - h / 2) * height)
                x2, y2 = min(float(width), (cx + w / 2) * width), min(float(height), (cy + h / 2) * height)
                if x2 - x1 <= 0 or y2 - y1 <= 0:
                    clipped += 1
                    continue
                bbox = [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)]
                self.annotations.append(Annotation(id=len(self.annotations), image_id=image_id, bbox=bbox,
                                                   area=round(bbox[2] * bbox[3], 2)))
            self.images.append(Image(id=image_id, file_name=f"{rel}/images/{name}", width=width, height=height,
                                     dataset="airesq_bench", group=m["date"] if m else "unknown",
                                     modality="thermal", camera="DJI"))
        self.report = {"images_without_label_skipped": no_label, "boxes_outside_image": clipped,
                       "empty_images": len(self.images) - len({a.image_id for a in self.annotations})}
        dataset = CocoDataset(images=self.images, annotations=self.annotations, categories=self.categories)
        os.makedirs(out_json_dir, exist_ok=True)
        path = os.path.join(out_json_dir, "airesq_bench.json")
        with open(path, "w", encoding="utf-8") as f:
            f.write(dataset.model_dump_json(indent=4, exclude_none=True))
        return [(path, len(self.images), len(self.annotations))]


CONVERTERS: dict[str, type[ConvertDataset]] = {
    "airesq": ConvertAiresq,
    "airesq_bench": ConvertAiresqBenchmark,
    "kios": ConvertKios,
    "wisard": ConvertWiSARD,
    "sard": ConvertSard,
    "nomad": ConvertNomad,
    "heridal": ConvertHeridal,
}


def main() -> None:
    import sys
    sys.stdout.reconfigure(errors="replace")   # Windows console (cp1252) cannot print → × ≥
    import argparse

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dataset", choices=sorted(CONVERTERS))
    p.add_argument("--src", help="raw dataset folder (default: data/raw/<dataset>)")
    p.add_argument("--out", default="data/coco", help="output folder for the COCO json file(s)")
    args = p.parse_args()
    src = args.src or os.path.join("data", "raw", args.dataset)
    converter = CONVERTERS[args.dataset]()
    for path, n_images, n_boxes in converter.convert_to_coco(src, args.out):
        print(f"{path}: {n_images} images, {n_boxes} boxes")
    report = getattr(converter, "report", {})
    if isinstance(converter, (ConvertNomad, ConvertHeridal, ConvertAiresq, ConvertAiresqBenchmark)):
        print(f"  {report}")
    elif isinstance(converter, ConvertSard):
        for part, v in report.items():
            print(f"  {part}: {v}")
    elif report:
        unlabelled = sum(v["without_label_file"] for v in report.values())
        outside = sum(v["boxes_outside_image"] for v in report.values())
        dropped = sum(v.get("dropped", 0) for v in report.values())
        print(f"images without a label file: {unlabelled} | frames skipped, no trustworthy labels: {dropped} "
              f"| boxes entirely outside the image (dropped): {outside}")
        for folder, v in converter.count_mismatches().items():
            print(f"  count.txt differs in {folder}: ours {v['people']} people / {v['images']} images, "
                  f"count.txt {v['count_txt']['people']} / {v['count_txt']['images']}")


if __name__ == "__main__":
    main()
