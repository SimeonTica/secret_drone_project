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
        ("wisard_thermal.json", 2, 2)]                                         # visible: no labels at all

    th = json.loads((tmp_path / "out" / "wisard_thermal.json").read_text())
    assert all((tmp_path / i["file_name"]).exists() for i in th["images"])     # paths relative to data/raw
    assert {(i["group"], i["camera"], i["modality"], i["width"]) for i in th["images"]} == {("Airfield", "FLIR", "thermal", 640)}
    boxes = sorted(a["bbox"] for a in th["annotations"])
    assert boxes == [[288, 204.8, 64, 102.4], [601.6, 204.8, 38.4, 102.4]]   # second one clipped at x = 640
    assert {a["image_id"] for a in th["annotations"]} == {0}                  # both boxes on the first frame

    assert not (tmp_path / "out" / "wisard_visible.json").exists()           # image without label skipped
    assert conv.report["200717_Mission_FLIR_VIS"]["without_label_file"] == 1
    assert conv.report["200717_Mission_FLIR_VIS"]["dropped"] == 1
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


# --- NOMAD ---
from detection.data.convert import ConvertNomad


def make_nomad(tmp_path, downloaded=("Actor001_a50_f0001.jpg", "Actor002_a90_f0005.jpg")):
    root = tmp_path / "nomad"
    (root / "annotations").mkdir(parents=True)
    entries = [
        {"file_name": "Actor001_a50_f0001.jpg", "width": 200, "height": 100,
         "annotations": [{"bbox": [10.0, 20.0, 30.0, 40.0], "bbox_mode": 1, "visibility": "70"}]},
        {"file_name": "Actor001_a50_f0009.jpg", "width": 200, "height": 100,          # not downloaded
         "annotations": [{"bbox": [10.0, 20.0, 30.0, 40.0], "bbox_mode": 1, "visibility": "100"}]},
        {"file_name": "Actor002_a90_f0005.jpg", "width": 200, "height": 100,
         "annotations": [{"bbox": [190.0, 90.0, 30.0, 40.0], "bbox_mode": 1, "visibility": "0"}]},  # clipped
    ]
    (root / "annotations" / "annotations.json").write_text(json.dumps(entries))
    (root / "annotations" / "metadata.json").write_text(json.dumps([
        {"id": 1, "environmental": {"location": "School (Nature)"}},
        {"id": 2, "environmental": {"location": "Golf Course"}}]))
    for name in downloaded:
        seq = name.rsplit("_f", 1)[0]
        d = root / "images" / name.split("_")[0] / seq
        d.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (200, 100)).save(d / name)
    return root


def test_nomad_conversion_uses_downloaded_frames_only(tmp_path):
    conv = ConvertNomad()
    conv.convert_to_coco(str(make_nomad(tmp_path)), str(tmp_path / "out"))
    d = json.loads((tmp_path / "out" / "nomad.json").read_text())
    assert [i["file_name"].rsplit("/", 1)[1] for i in d["images"]] == ["Actor001_a50_f0001.jpg", "Actor002_a90_f0005.jpg"]
    assert all((tmp_path / i["file_name"]).exists() for i in d["images"])       # paths relative to data/raw
    assert [i["group"] for i in d["images"]] == ["School", "GolfCourse"]        # School (Nature) merged
    assert [i["altitude_m"] for i in d["images"]] == [50.0, 90.0]
    assert d["annotations"][0]["bbox"] == [10.0, 20.0, 30.0, 40.0] and d["annotations"][0]["visibility"] == 70
    assert d["annotations"][1]["bbox"] == [190.0, 90.0, 10.0, 10.0]            # clipped to the image
    assert conv.report["frames_not_downloaded"] == 1


# --- HERIDAL ---
from detection.data.convert import ConvertHeridal


def make_heridal(tmp_path):
    root = tmp_path / "heridal"
    (root / "Annotations").mkdir(parents=True)
    (root / "JPEGImages").mkdir()
    def voc(objs):
        o = "".join(f"<object><name>person</name><bndbox><xmin>{a}</xmin><ymin>{b}</ymin><xmax>{c}</xmax>"
                    f"<ymax>{d}</ymax></bndbox></object>" for a, b, c, d in objs)
        return f"<annotation><size><width>400</width><height>300</height></size>{o}</annotation>"
    (root / "Annotations" / "train_GOR_0001.xml").write_text(voc([(10, 20, 40, 60), (390, 290, 420, 330)]))
    (root / "Annotations" / "test_ZRI_0002.xml").write_text(voc([]))        # real empty photo
    for stem in ("train_GOR_0001", "test_ZRI_0002", "train_MED_0003"):       # MED has no xml: skipped
        Image.new("RGB", (400, 300)).save(root / "JPEGImages" / f"{stem}.jpg")
    return root


def test_heridal_conversion(tmp_path):
    conv = ConvertHeridal()
    conv.convert_to_coco(str(make_heridal(tmp_path)), str(tmp_path / "out"))
    d = json.loads((tmp_path / "out" / "heridal.json").read_text())
    assert [(i["group"], i["split_orig"]) for i in d["images"]] == [("ZRI", "test"), ("GOR", "train")]
    assert all((tmp_path / i["file_name"]).exists() for i in d["images"])
    assert [a["bbox"] for a in d["annotations"]] == [[10.0, 20.0, 30.0, 40.0], [390.0, 290.0, 10.0, 10.0]]
    assert conv.report == {"images_without_xml_skipped": 1, "xml_without_image_skipped": 0,
                           "boxes_outside_image": 0, "empty_photos": 1}


def make_airesq(tmp_path):
    import json
    root = tmp_path / "airesq" / "AIResQ"
    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir()
    for name, size in [("AA070101_1.png", (200, 100)), ("AB070102.png", (200, 100)), ("AC120801.png", (100, 50))]:
        Image.new("L", size).save(root / "images" / name)
    coco = {"images": [{"id": 7, "file_name": "AA070101_1.png", "width": 200, "height": 100},
                       {"id": 8, "file_name": "AB070102.png", "width": 200, "height": 100},
                       {"id": 9, "file_name": "AC120801.png", "width": 100, "height": 50}],
            "annotations": [{"id": 1, "image_id": 7, "category_id": 1, "bbox": [190, 10, 20, 30]},   # crosses the edge
                            {"id": 2, "image_id": 9, "category_id": 1, "bbox": [5, 5, 10, 10]}],
            "categories": [{"id": 1, "name": "person"}]}
    meta = {"07-01": {"filenames": ["AA070101_1.png", "AB070102.png"], "location": "Oberstdorf (Kemptener Huette)",
                      "weather": "percipitation", "surface": "snow free", "season": "summer"},
            "12-08": {"filenames": ["AC120801.png"], "location": "Reuterwanne", "weather": "cloudy",
                      "surface": "snow covered", "season": "winter"}}
    (root / "labels.json").write_text(json.dumps(coco))
    (root / "metadata.json").write_text(json.dumps(meta))
    return tmp_path / "airesq"


def test_airesq_conversion(tmp_path):
    import json
    from detection.data.convert import ConvertAiresq
    src = make_airesq(tmp_path)
    conv = ConvertAiresq()
    [(path, n_img, n_box)] = conv.convert_to_coco(str(src), str(tmp_path / "coco"))
    assert (n_img, n_box) == (3, 2)
    d = json.load(open(path))
    imgs = {i["file_name"]: i for i in d["images"]}
    a = imgs["airesq/AIResQ/images/AA070101_1.png"]
    assert a["group"] == "Oberstdorf_KemptenerHuette" and a["modality"] == "thermal"
    assert a["weather"] == "precipitation" and a["season"] == "summer"
    assert imgs["airesq/AIResQ/images/AC120801.png"]["group"] == "Reuterwanne"
    box = next(b for b in d["annotations"] if b["image_id"] == a["id"])
    assert box["bbox"] == [190, 10, 10, 30]                       # clipped at the right edge
    assert conv.report["empty_images"] == 1 and conv.report["locations"] == 2


def test_airesq_benchmark_conversion(tmp_path):
    import json
    from detection.data.convert import ConvertAiresqBenchmark
    root = tmp_path / "airesq_bench" / "Benchmark"
    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir()
    Image.new("RGB", (640, 512)).save(root / "images" / "DJI_20240612101500_0001_T.JPG")
    Image.new("RGB", (640, 512)).save(root / "images" / "DJI_0783_T.JPG")
    Image.new("RGB", (640, 512)).save(root / "images" / "DJI_20240612101502_0002_T.JPG")   # no label: skipped
    (root / "labels" / "DJI_20240612101500_0001_T.txt").write_text("0 0.5 0.5 0.1 0.1\n0 0.99 0.5 0.04 0.1\n")
    (root / "labels" / "DJI_0783_T.txt").write_text("")
    conv = ConvertAiresqBenchmark()
    [(path, n_img, n_box)] = conv.convert_to_coco(str(tmp_path / "airesq_bench"), str(tmp_path / "coco"))
    assert (n_img, n_box) == (2, 2)
    d = json.load(open(path))
    groups = {i["file_name"].split("/")[-1]: i["group"] for i in d["images"]}
    assert groups == {"DJI_0783_T.JPG": "unknown", "DJI_20240612101500_0001_T.JPG": "20240612"}
    assert d["annotations"][0]["bbox"] == [288.0, 230.4, 64.0, 51.2]
    assert abs(d["annotations"][1]["bbox"][2] - (640 - 620.8)) < 0.01      # clipped at the edge
    assert conv.report == {"images_without_label_skipped": 1, "boxes_outside_image": 0, "empty_images": 1}


def test_wisard_clean_rules(tmp_path):
    from detection.data import wisard_clean as wc
    raw = tmp_path / "raw"
    stopped = raw / "wisard" / "210924_FHL_Enterprise_IR_0404"
    stopped.mkdir(parents=True)
    for i, text in enumerate(["0 0.5 0.5 0.1 0.1", "", "0 0.5 0.5 0.1 0.1", "", ""]):
        Image.new("RGB", (8, 8)).save(stopped / f"f{i}.jpg")
        (stopped / f"f{i}.txt").write_text(text)
    wc._folder_state.cache_clear()
    keep = [wc.keep_frame(f"wisard/210924_FHL_Enterprise_IR_0404/f{i}.jpg", str(raw)) for i in range(5)]
    assert keep == [True, True, True, False, False]                            # tail after last label cut
    assert not wc.keep_frame("wisard/210812_Hannegan_Enterprise_VIS_0053/x.jpg", str(raw))
    assert wc.keep_frame("sard/SARD/gss1.jpg", str(raw))
    data = {"images": [{"id": 1, "file_name": "t1.jpg", "source_file": "wisard/210924_FHL_Enterprise_IR_0404/f4.jpg"},
                       {"id": 2, "file_name": "t2.jpg", "source_file": "wisard/210924_FHL_Enterprise_IR_0404/f0.jpg"}],
            "annotations": [{"id": 5, "image_id": 2}]}
    new, n_img, n_box = wc.filter_coco(data, str(raw))
    assert [i["id"] for i in new["images"]] == [2] and n_img == 1 and n_box == 0


def test_drop_tiles_only_listed_datasets():
    from detection.data.drop_tiles import filter_list, tiles_to_drop
    items = {"a.jpg": {"ds": "wisard"}, "b.jpg": {"ds": "airesq"}, "c.jpg": {"ds": "kios"}}
    check = {"detections": {"a.jpg": [[0, 0, 5, 5, 0.6]], "b.jpg": [[0, 0, 5, 5, 0.9]], "c.jpg": [[0, 0, 5, 5, 0.3]]}}
    drop = tiles_to_drop(check, items, 0.5)
    assert drop == {"a.jpg"}                         # airesq kept (real false alarms), kios below 0.5
    data = {"images": [{"id": 1, "file_name": "a.jpg"}, {"id": 2, "file_name": "c.jpg"}],
            "annotations": [{"id": 1, "image_id": 1}, {"id": 2, "image_id": 2}]}
    new, n = filter_list(data, drop)
    assert n == 1 and [i["id"] for i in new["images"]] == [2] and [a["id"] for a in new["annotations"]] == [2]
