"""Download the public RGB disease / pest-damage sets listed in docs/agri/RGB_Symptom_Datasets.md
(commercial licence, disease named) into data/agri/rgb_symptoms/<name>/.

Smallest set first. Files already on disk with the right size are skipped, so a rerun resumes.
Stops before a file that would leave less than --min-free-gb on the disk.
Usage: python scripts/agri/download_symptom_sets.py [--only name1,name2] [--dry-run]
"""
import argparse
import concurrent.futures as cf
import os
import shutil
import sys
import time

import requests

OUT = "data/agri/rgb_symptoms"
SETS = [  # (folder, repository, id)
    ("wheat_jic", "zenodo", "7573133"),
    ("wheat_leaf_et", "mendeley", "wgd66f8n6h"),
    ("wheat_n_leafrust_in", "mendeley", "th422bg4yd"),
    ("barley_netblotch_scald_et", "mendeley", "8nzpnwkncp"),
    ("maize_field_za", "figshare", "20237613"),
    ("maize_ccmt_gh", "mendeley", "bwh3zbpkpv"),
    ("maize_multiformat_bd", "mendeley", "sb4wwjs8bz"),
    ("maize_n_deficiency", "mendeley", "g7xnn2bm4g"),
    ("maize_npk_in", "mendeley", "34gb2gr7p2"),
    ("maize_leaf_insect_damage", "mendeley", "hmkd6nbngr"),
    ("maize_beet_armyworm", "mendeley", "xwnvpkpkxk"),
    ("sunflower_leaf_bd", "mendeley", "c5mxmfmprt"),
    ("sunflower_bari_bd", "mendeley", "b83hmrzth8"),
    ("soybean_asdid", "zenodo", "7304859"),
    ("soybean_multiclass", "mendeley", "6fhphxg297"),
    ("soybean_mh_uav_in", "mendeley", "hkbgh5s3b7"),
    ("soybean_pests_br", "mendeley", "bycbh73438"),
    ("potato_lateblight_pe", "mendeley", "kh8xjh2zyh"),
    ("grape_escayard", "zenodo", "10362568"),
    ("grape_gvlid", "mendeley", "wkymf8bhcg"),
    ("plantdoc", "github", "pratikkayal/PlantDoc-Dataset"),
    # added 2026-11-28 for classes with few real photos (all CC BY 4.0); none of them is an eval_public test source
    ("maize_seasonal_bd", "mendeley", "vy629dngm8"),  # Natore, Bangladesh: common rust, gray leaf spot, healthy
    # Cornell NLB drone images (Wiesner-Hanks 2018, CC0), 55 GB; labels: data/agri/drone_public/maize_nlb_drone_us.
    # Needs ~70 GB free: run it alone after shrink_symptom_sets.py, with --only maize_nlb_drone
    ("maize_nlb_drone", "osf", "vfawp"),
]
S = requests.Session()


def get_json(url):
    for attempt in range(8):  # big Mendeley listings arrive cut off; Mendeley / OSF answer 5xx / 429 for minutes
        try:
            r = S.get(url, timeout=300)
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, ValueError) as e:
            print(f"  listing retry {attempt + 1}: {url}: {str(e)[:80]}", flush=True)
            time.sleep(15 * (attempt + 1))
    raise RuntimeError(f"listing failed: {url}")


def file_list(repo, rid):
    """[(relative path, size, url)]"""
    if repo == "zenodo":
        d = get_json(f"https://zenodo.org/api/records/{rid}")
        # ASDID ships "unused_*" leftovers next to the real classes
        return [(f["key"], f["size"], f["links"]["self"]) for f in d["files"] if not f["key"].startswith("unused_")]
    if repo == "figshare":
        d = get_json(f"https://api.figshare.com/v2/articles/{rid}")
        return [(f["name"], f["size"], f["download_url"]) for f in d["files"]]
    if repo == "mendeley":
        d = get_json(f"https://data.mendeley.com/public-api/datasets/{rid}")
        folders = {f["id"]: f for f in get_json(f"https://data.mendeley.com/public-api/datasets/{rid}/folders/{d['version']}")}

        def path(fid):
            parts = []
            while fid in folders:
                parts.append(folders[fid]["name"])
                fid = folders[fid].get("parent_id")
            return parts[::-1]
        files = [(os.path.join(*path(f.get("folder_id")), f["filename"]), f["size"], f["content_details"]["download_url"])
                 for f in d["files"]]
        return [f for f in files if "augment" not in f[0].lower()]  # augmented copies: we augment ourselves
    if repo == "osf":  # single OSF file id
        url = f"https://osf.io/download/{rid}/"
        r = S.head(url, allow_redirects=True, timeout=60)
        r.raise_for_status()
        return [(r.url.rsplit("/", 1)[-1], int(r.headers["Content-Length"]), url)]
    raise ValueError(repo)


def fetch(dest, size, url, min_free):
    if os.path.exists(dest) and os.path.getsize(dest) == size:
        return 0
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    part = dest + ".part"
    have = os.path.getsize(part) if os.path.exists(part) else 0
    assert shutil.disk_usage(os.path.dirname(dest)).free - (size - have) > min_free, f"disk would drop below the limit: {dest}"
    for attempt in range(10):
        try:
            have = os.path.getsize(part) if os.path.exists(part) else 0
            with S.get(url, stream=True, timeout=120, headers={"Range": f"bytes={have}-"} if have else {}) as r:
                r.raise_for_status()
                # resume when the server honours Range (206), otherwise start over
                with open(part, "ab" if r.status_code == 206 else "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
            if os.path.getsize(dest + ".part") == size:
                os.replace(dest + ".part", dest)
                return size
            print(f"  size mismatch, retry: {dest}", flush=True)
        except (requests.RequestException, OSError) as e:
            print(f"  retry {attempt + 1}: {dest}: {e}", flush=True)
    raise RuntimeError(f"failed: {dest}")


def main(a):
    only = set(a.only.split(",")) if a.only else None
    plan = []
    for name, repo, rid in SETS:
        if only and name not in only:
            continue
        files = [] if repo == "github" else file_list(repo, rid)
        plan.append((sum(s for _, s, _ in files), name, repo, rid, files))
    plan.sort()
    print(f"{len(plan)} sets, {sum(p[0] for p in plan) / 1e9:.1f} GB (+ PlantDoc git clone), "
          f"free {shutil.disk_usage('.').free / 1e9:.0f} GB", flush=True)
    for total, name, repo, rid, files in plan:
        print(f"{name}: {len(files)} files, {total / 1e9:.2f} GB", flush=True)
    if a.dry_run:
        return
    min_free = a.min_free_gb * 1e9
    failed = []
    for total, name, repo, rid, files in plan:
        d = os.path.join(OUT, name)
        try:
            if repo == "github":  # zip of the repo: PlantDoc has file names with "?" that Windows cannot check out
                dest = os.path.join(d, "master.zip")
                if not os.path.exists(dest):
                    os.makedirs(d, exist_ok=True)
                    with S.get(f"https://codeload.github.com/{rid}/zip/refs/heads/master", stream=True, timeout=300) as r:
                        r.raise_for_status()
                        with open(dest + ".part", "wb") as f:
                            for chunk in r.iter_content(1 << 20):
                                f.write(chunk)
                    os.replace(dest + ".part", dest)
                print(f"done {name}: {os.path.getsize(dest) / 1e9:.2f} GB", flush=True)
                continue
            with cf.ThreadPoolExecutor(8 if len(files) > 20 else 2) as ex:
                got = sum(ex.map(lambda f: fetch(os.path.join(d, f[0]), f[1], f[2], min_free), files))
            print(f"done {name}: {len(files)} files, {got / 1e9:.2f} GB new, "
                  f"free {shutil.disk_usage('.').free / 1e9:.0f} GB", flush=True)
        except Exception as e:  # one broken set must not stop the others; a rerun retries it
            failed.append(name)
            print(f"FAILED {name}: {e}", flush=True)
    print(f"failed: {failed}" if failed else "all sets done", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--only", default="")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--min-free-gb", type=float, default=15)
    sys.exit(main(p.parse_args()))
