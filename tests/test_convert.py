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
