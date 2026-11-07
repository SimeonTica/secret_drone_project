import json

import pytest
from PIL import Image

from detection.data.convert import ConvertKios


@pytest.mark.parametrize("stem, group", [
    ("0_people_0007_3645", "people_0007"),
    ("1_peoplepegia_1125", "peoplepegia"),
    ("1001_ppl_2_01301_crop", "ppl_2"),
    ("1001_ppl_00751_crop", "ppl"),
    ("12_ppl_4_04201", "ppl_4"),
])
def test_kios_group_from_file_name(stem, group):
    assert ConvertKios.group_of(stem) == group


VOC = """<annotation><filename>WRONG_NAME.jpg</filename>
<size><width>1920</width><height>1080</height><depth>3</depth></size>
{objects}</annotation>"""
OBJ = "<object><name>people</name><bndbox><xmin>{}</xmin><ymin>{}</ymin><xmax>{}</xmax><ymax>{}</ymax></bndbox></object>"


def make_kios(tmp_path):
    root = tmp_path / "kios"
    for split in ["Train", "Valid", "Test"]:
        (root / "Images" / split).mkdir(parents=True)
        (root / "Annotations" / "VOC" / split).mkdir(parents=True)
    # the Test image is really 3840×2160 although its XML says 1920×1080 (like KIOS's ppl* groups)
    for split, stem, boxes, size in [("Train", "0_people_0007_1", [(10, 20, 25, 30), (100, 100, 112, 113)], (1920, 1080)),
                                     ("Test", "5_ppl_9", [(10, 20, 15, 30)], (3840, 2160))]:
        Image.new("RGB", size).save(root / "Images" / split / f"{stem}.jpg")
        objects = "".join(OBJ.format(*b) for b in boxes)
        (root / "Annotations" / "VOC" / split / f"{stem}.xml").write_text(VOC.format(objects=objects))
    return root


def test_kios_conversion_ignores_broken_filename_tag(tmp_path):
    ConvertKios().convert_to_coco(str(make_kios(tmp_path)), str(tmp_path / "out"))
    d = json.loads((tmp_path / "out" / "kios.json").read_text())

    names = {img["file_name"] for img in d["images"]}
    assert names == {"kios/Images/Train/0_people_0007_1.jpg", "kios/Images/Test/5_ppl_9.jpg"}
    assert all((tmp_path / n).exists() for n in names)          # paths relative to the raw-data root
    assert len(d["annotations"]) == 3                           # every box, not one per image
    train = next(i for i in d["images"] if i["split_orig"] == "train")
    boxes = [a["bbox"] for a in d["annotations"] if a["image_id"] == train["id"]]
    assert boxes == [[10, 20, 15, 10], [100, 100, 12, 13]]       # VOC corners → COCO x, y, w, h
    assert train["group"] == "people_0007"
    test = next(i for i in d["images"] if i["split_orig"] == "test")
    assert (test["width"], test["height"]) == (3840, 2160)               # real size, not the XML's
    assert [a["bbox"] for a in d["annotations"] if a["image_id"] == test["id"]] == [[20, 40, 10, 20]]


# ---------------------------------------------------------------- WiSARD
from detection.data.convert import ConvertWiSARD


@pytest.mark.parametrize("folder, expected", [
    ("210327_Airfield_FLIR_IR_1", ("Airfield", "FLIR", "thermal")),
    ("200717_Mission_FLIR_VIS", ("Mission", "FLIR", "visible")),                   # no run number
    ("200426_SkookumCreek_Mavic_Mini_VIS_0006", ("SkookumCreek", "Mavic_Mini", "visible")),
    ("210417_MtErie_Enterprise_IR_0004", ("MtErie", "Enterprise", "thermal")),
])
def test_wisard_folder_names(folder, expected):
    m = ConvertWiSARD.parse_folder(folder)
    assert (m["group"], m["camera"], m["modality"]) == expected


def test_wisard_rejects_unknown_folder_names():
    with pytest.raises(ValueError):
        ConvertWiSARD.parse_folder("README_stuff")


def test_wisard_yolo_to_coco_and_clipping():
    # centre (0.5, 0.5), 10 % × 20 % of a 1000×500 image → 100×100 box at (450, 200)
    assert ConvertWiSARD.yolo_to_coco(0.5, 0.5, 0.1, 0.2, 1000, 500) == [450, 200, 100, 100]
    assert ConvertWiSARD.yolo_to_coco(0.0, 0.5, 0.1, 0.2, 1000, 500) == [0, 200, 50, 100]     # half outside
    assert ConvertWiSARD.yolo_to_coco(1.2, 0.5, 0.1, 0.2, 1000, 500) is None                   # fully outside


def make_wisard(tmp_path):
    root = tmp_path / "wisard"
    ir = root / "210327_Airfield_FLIR_IR_1"
    vis = root / "200717_Mission_FLIR_VIS"
    ir.mkdir(parents=True), vis.mkdir()
    flir = "20210327_120445_IR_H264 (1-6-2022 8-28-04 AM).mp4_0000"           # dots in the name
    Image.new("RGB", (640, 512)).save(ir / f"{flir}0.jpg")
    Image.new("RGB", (640, 512)).save(ir / f"{flir}1.jpg")
    (ir / f"{flir}0.txt").write_text("0 0.5 0.5 0.1 0.2\n\n0 0.99 0.5 0.1 0.2")   # empty line, 2nd box clipped, no final newline
    (ir / f"{flir}1.txt").write_text("")                                          # empty label file
    (ir / "count.txt").write_text("Number of humans: 2\n number of images: 2")
    Image.new("RGB", (3840, 2160)).save(vis / "a_00000001.jpeg")                   # .jpeg, no label file at all
    return root


def test_wisard_conversion(tmp_path):
    conv = ConvertWiSARD()
    written = conv.convert_to_coco(str(make_wisard(tmp_path)), str(tmp_path / "out"))
    assert sorted((p.split("\\")[-1].split("/")[-1], n, a) for p, n, a in written) == [
        ("wisard_thermal.json", 2, 2), ("wisard_visible.json", 1, 0)]

    th = json.loads((tmp_path / "out" / "wisard_thermal.json").read_text())
    assert all((tmp_path / i["file_name"]).exists() for i in th["images"])     # paths relative to data/raw
    assert {(i["group"], i["camera"], i["modality"], i["width"]) for i in th["images"]} == {("Airfield", "FLIR", "thermal", 640)}
    boxes = sorted(a["bbox"] for a in th["annotations"])
    assert boxes == [[288, 204.8, 64, 102.4], [601.6, 204.8, 38.4, 102.4]]   # second one clipped at x = 640
    assert {a["image_id"] for a in th["annotations"]} == {0}                  # both boxes on the first frame

    vis = json.loads((tmp_path / "out" / "wisard_visible.json").read_text())
    assert vis["images"][0]["width"] == 3840 and vis["annotations"] == []     # image without label kept, empty
    assert conv.report["200717_Mission_FLIR_VIS"]["without_label_file"] == 1
    assert conv.count_mismatches() == {}                                       # matches count.txt


def test_wisard_rejects_other_classes(tmp_path):
    root = make_wisard(tmp_path)
    label = next((root / "210327_Airfield_FLIR_IR_1").glob("*0.txt"))
    label.write_text("1 0.5 0.5 0.1 0.1")
    with pytest.raises(ValueError, match="unexpected class"):
        ConvertWiSARD().convert_to_coco(str(root), str(tmp_path / "out"))


# ---------------------------------------------------------------- SARD
from detection.data.convert import ConvertSard

SARD_VOC = """<annotation><filename>{stem}.jpg</filename>
<size><width>1920</width><height>1080</height><depth>3</depth></size>
{objects}</annotation>"""
SARD_OBJ = ("<object><name>{}</name><truncated>{}</truncated><difficult>0</difficult>"
            "<bndbox><xmin>{}</xmin><ymin>{}</ymin><xmax>{}</xmax><ymax>{}</ymax></bndbox></object>")


@pytest.mark.parametrize("frame, scene", [(1, "quarry"), (283, "quarry"), (288, "meadow_pond"),
                                          (1107, "meadow_pond"), (1108, "forest_road"), (1337, "hillside"), (2104, "hillside")])
def test_sard_scene_from_frame_number(frame, scene):
    assert ConvertSard.scene_of(frame) == scene


def test_sard_pose_names():
    assert [ConvertSard.pose_of(n) for n in ("stands", "laying_down", "Walking", "seated", "Running", "not_defined", "Not-defined")] == \
        ["standing", "lying", "walking", "sitting", "running", "not_defined", "not_defined"]
    with pytest.raises(ValueError):
        ConvertSard.pose_of("dog")


def make_sard(tmp_path):
    root = tmp_path / "sard"
    (root / "SARD").mkdir(parents=True)
    frames = {"gss5": [("stands", 0, (10, 20, 30, 60)), ("laying_down", 1, (100, 100, 160, 120))],
              "gss1200": [("Walking", 0, (500, 500, 520, 540))]}
    for stem, objs in frames.items():
        Image.new("RGB", (1920, 1080)).save(root / "SARD" / f"{stem}.jpg")
        (root / "SARD" / f"{stem}.xml").write_text(SARD_VOC.format(stem=stem, objects="".join(
            SARD_OBJ.format(n, t, *b) for n, t, b in objs)))
    Image.new("RGB", (1920, 1080)).save(root / "SARD" / "gss806.jpg")          # image without a label: skipped
    for folder in ("train_corr", "snow"):
        (root / "Corr" / folder).mkdir(parents=True)
    Image.new("RGB", (1920, 1080)).save(root / "Corr" / "train_corr" / "0001.jpg")
    Image.new("RGB", (1920, 1080)).save(root / "Corr" / "snow" / "0001.jpg")
    head = "filename,width,height,class,xmin,ymin,xmax,ymax\n"
    # rows in another order than the XML; 0002.jpg is listed but its image is missing
    (root / "Corr" / "train_labels.csv").write_text(head + "0001.jpg,1920,1080,Lying,100,100,160,120\n"
                                                    "0001.jpg,1920,1080,Standing,10,20,30,60\n"
                                                    "0002.jpg,1920,1080,Walking,500,500,520,540\n")
    (root / "Corr" / "val_labels.csv").write_text(head + "0001.jpg,1920,1080,Walking,500,500,520,540\n")
    return root


def test_sard_conversion(tmp_path):
    conv = ConvertSard()
    written = conv.convert_to_coco(str(make_sard(tmp_path)), str(tmp_path / "out"))
    assert sorted((p.split("\\")[-1].split("/")[-1], n, a) for p, n, a in written) == [
        ("sard.json", 2, 3), ("sard_corr.json", 2, 3)]

    d = json.loads((tmp_path / "out" / "sard.json").read_text())
    assert all((tmp_path / i["file_name"]).exists() for i in d["images"])
    img = {i["file_name"]: i for i in d["images"]}
    assert img["sard/SARD/gss5.jpg"]["group"] == "quarry" and img["sard/SARD/gss1200.jpg"]["group"] == "forest_road"
    anns = sorted((a["bbox"], a["pose"], a["truncated"]) for a in d["annotations"])
    assert anns == [([10, 20, 20, 40], "standing", False), ([100, 100, 60, 20], "lying", True),
                    ([500, 500, 20, 40], "walking", False)]
    assert conv.report["SARD"]["skipped_without_label"] == ["gss806"]

    c = json.loads((tmp_path / "out" / "sard_corr.json").read_text())
    corr = {i["file_name"]: i for i in c["images"]}
    mixed, snow = corr["sard/Corr/train_corr/0001.jpg"], corr["sard/Corr/snow/0001.jpg"]
    assert (mixed["source"], mixed["group"], mixed["corruption"]) == ("sard/SARD/gss5.jpg", "quarry", "mixed")
    assert (snow["source"], snow["group"], snow["corruption"]) == ("sard/SARD/gss1200.jpg", "forest_road", "snow")
    assert sorted(a["pose"] for a in c["annotations"] if a["image_id"] == mixed["id"]) == ["lying", "standing"]  # from the XML
    assert conv.report["Corr/train_corr"] == {"images": 1, "missing_files": 1}


def test_sard_corr_must_match_one_frame(tmp_path):
    root = make_sard(tmp_path)
    (root / "Corr" / "val_labels.csv").write_text("filename,width,height,class,xmin,ymin,xmax,ymax\n"
                                                  "0001.jpg,1920,1080,Walking,501,500,520,540\n")   # 1 px off
    with pytest.raises(ValueError, match="matches 0 SARD frames"):
        ConvertSard().convert_to_coco(str(root), str(tmp_path / "out"))
