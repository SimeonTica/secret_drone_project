"""Barley field tiles: real field canopy + lesions pasted from the paper photos.

The only barley disease photos (barley_netblotch_scald_et) are single leaves on paper (user 2026-11-28: no lab
photos), so their lesions are pasted onto real barley canopy instead (user 2026-11-28: use both sets):
- Montana barley plots, Mavic 2 Pro at 27 m (Killian et al. 2023, CC0, zenodo 7951745; 4 green dates in BARLEY_MT):
  native-resolution crops (~2 m, a leaf is ~2 px wide, so disease = discoloured canopy patches, canopy_tile)
- MiPlo-B control containers, smartphone photos of outdoor barley mini plots (Yi et al. 2024, CC BY-NC-SA 4.0:
  non-commercial, licence to be settled before selling; sample in MIPLO from download_miplo_ctrl.py): close crops,
  leaves visible, lesions at leaf scale like the other crops (transfer_symptoms.make_tile)

- healthy: --per-class tiles, 2/3 crops as they are, 1/3 through the same pasting with healthy-leaf patches (pasting
  alone must not mean "diseased")
- net_blotch / scald: --per-class tiles each, that class's lesion patches on random crops
- names start with "grp-<group>__": neighbouring Montana frames overlap 70 % and MiPlo has ~20 views of a container per
  date, so build_symptom_dataset.py keeps each group inside one split (no near-copy of a train tile in val / test)

Usage: python scripts/agri/barley_field_tiles.py   (then build_symptom_dataset.py picks up BARLEY_TILES/<class>)
Output: data/agri/barley_tiles/{healthy,net_blotch,scald}/*.jpg
"""
import argparse
import glob
import multiprocessing as mp
import os
import random
import re
import shutil

import cv2

import transfer_symptoms as T

BARLEY_MT = "data/agri/drone_public/barley_mt_dryad/frames"
MIPLO = "data/agri/drone_public/miplo_b/ctrl"
PAPER = "data/agri/rgb_symptoms/barley_netblotch_scald_et/*/Experiment"
OUT = "data/agri/barley_tiles"
CELLS = "data/agri/barley_tiles_cells"  # all crops; not under OUT, whose subfolders are classes
CELL = 672
SRC = {"healthy": "Healthy", "net_blotch": "Net Blotch", "scald": "Scald"}


def crops(job):
    """one photo -> [(group, 336 px BGR crop)] of green canopy"""
    path, group, i = job
    im = cv2.imread(path)
    rng = random.Random(path)
    if group.startswith("mt"):  # drone frame: native resolution (closest this set gets), non-overlapping cells
        boxes = []
        for y in range(0, im.shape[0] - CELL + 1, CELL):
            for x in range(0, im.shape[1] - CELL + 1, CELL):
                side = rng.randint(T.TILE, int(1.3 * T.TILE))
                boxes.append((y + rng.randint(0, CELL - side), x + rng.randint(0, CELL - side), side))
    else:  # phone photo: a few close crops
        m = min(im.shape[:2])
        boxes = []
        for _ in range(4):
            side = int(m * rng.uniform(0.25, 0.5))
            boxes.append((rng.randint(0, im.shape[0] - side), rng.randint(0, im.shape[1] - side), side))
    out = []
    for y, x, side in boxes:
        t = cv2.resize(im[y:y + side, x:x + side], (T.TILE, T.TILE), interpolation=cv2.INTER_AREA)
        if T.leaf_mask(t)[1].mean() >= 0.5:  # green canopy, not soil paths, box walls or sparse young rows
            out.append((group, t))
    return out


def canopy_tile(tile, bank, rng, diseased):
    """at 27 m a barley leaf is ~2 px wide: a lesion is sub-pixel, the disease shows as discoloured canopy patches with
    a few small necrotic flecks, so: 1-3 region recolours + small pastes, only on green plants (never on soil)"""
    lab = T.lab_f(tile)
    leaf, green = T.leaf_mask(tile)
    on = cv2.GaussianBlur(green.astype("float32"), (0, 0), 1.5)
    for _ in range(rng.randint(1, 3)):
        T.paste_region(lab, on, rng.choice(bank), rng)
    dt = cv2.distanceTransform(leaf.astype("uint8"), cv2.DIST_L2, 5)
    gray = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY)
    for _ in range(rng.randint(0, 6)):  # a few flecks; many looked like stamped dots
        T.paste(lab, on, dt, gray, rng.choice(bank), True, rng, None, 0.06)
    return T.finish(lab, tile, diseased)


def make(job):
    cls, n, cell_files, seed = job
    rng = random.Random(seed)
    srcs = sorted(glob.glob(f"{PAPER}/{SRC[cls]}/*"))
    bank = []
    for p in rng.sample(srcs, min(len(srcs), 250)):
        bank += T.source_patches(p, True, cls != "healthy", rng)
    got = 0
    for _ in range(n * 15):
        if got >= n:
            break
        f = rng.choice(cell_files)
        group = os.path.basename(f).split("__")[0]
        bg = cv2.imread(f)
        tile = (canopy_tile(bg, bank, rng, cls != "healthy") if group.startswith("grp-mt")
                else T.make_tile(bg, bank, True, rng, cls != "healthy"))
        if tile is not None:
            cv2.imwrite(f"{OUT}/{cls}/{group}__paste_{seed}_{got:05d}.jpg", tile, [cv2.IMWRITE_JPEG_QUALITY, 92])
            got += 1
    return cls, got, len(bank)


def main(a):
    for d in (OUT, CELLS):
        if os.path.exists(d):
            shutil.rmtree(d)
    for c in SRC:
        os.makedirs(f"{OUT}/{c}")
    os.makedirs(CELLS)
    jobs = []
    for d in sorted(glob.glob(f"{BARLEY_MT}/*")):
        date = re.sub(r"\W", "", os.path.basename(d))
        for i, f in enumerate(sorted(glob.glob(f"{d}/*.JPG"))[::3]):  # every 3rd frame: 70 % overlap
            jobs.append((f, f"mt{date}", i))  # whole flight: side passes overlap 70 % too, frame index can't tell
    for f in sorted(glob.glob(f"{MIPLO}/*.jpg")):
        jobs.append((f, "mp" + "".join(os.path.basename(f).split("_")[:2]), 0))  # genotype + container
    with mp.Pool(a.workers) as pool:
        cells = [c for cs in pool.imap(crops, jobs) for c in cs]
    cell_files = []
    for i, (g, t) in enumerate(cells):
        f = f"{CELLS}/grp-{g}__cell_{i:05d}.jpg"
        cv2.imwrite(f, t, [cv2.IMWRITE_JPEG_QUALITY, 92])
        cell_files.append(f)
    n_mp = sum(g.startswith("mp") for g, _ in cells)
    print(f"{len(jobs)} photos -> {len(cells)} canopy crops ({n_mp} MiPlo, {len(cells) - n_mp} Montana)", flush=True)
    rng = random.Random(0)
    for f in rng.sample(cell_files, min(len(cell_files), a.per_class * 2 // 3)):  # healthy as photographed
        shutil.copy(f, f"{OUT}/healthy/{os.path.basename(f)}")
    k = a.workers  # several jobs per class keep the pool busy; each builds its own patch bank
    n_paste = a.per_class - len(os.listdir(f"{OUT}/healthy"))
    jobs = [(c, -(-n // k), cell_files, f"{c}{s}") for c, n in (("net_blotch", a.per_class), ("scald", a.per_class),
                                                                ("healthy", n_paste)) for s in range(k)]
    with mp.Pool(a.workers) as pool:
        for cls, got, nb in pool.imap_unordered(make, jobs):
            print(f"{cls}: {got} tiles ({nb} patches)", flush=True)
    for c in SRC:
        print(c, len(os.listdir(f"{OUT}/{c}")))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--per-class", type=int, default=2100, help="tiles per class (whole groups go to val / test, train still >= 1500)")
    p.add_argument("--workers", type=int, default=3)
    main(p.parse_args())
