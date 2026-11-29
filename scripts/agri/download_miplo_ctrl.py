"""Stream MiPlo images.tar.gz part(s) from stdin and keep only barley control (healthy) photos, resized.

MiPlo-B (Yi et al., BMVC 2024; CC BY-NC-SA 4.0, non-commercial: licence to be settled before selling, user
2026-11-28): smartphone photos of barley mini plots outdoors, 7296 x 5472. Only a sample is downloaded (user: 20-30 GB,
i.e. part 0 of the 164 GB archive); members are read, never extracted, and saved under our own names.

Usage: curl -sL https://huggingface.co/datasets/jh-yi/MiPlo/resolve/main/images.tar.gz.0 |
       python -I scripts/agri/download_miplo_ctrl.py data/agri/drone_public/miplo_b
Output: <dir>/ctrl/g<genotype>_c<container>_<date>_<name>.jpg (2048 px long side)
"""
import json
import os
import sys
import tarfile

import cv2
import numpy as np

out = sys.argv[1]
meta = json.load(open(f"{out}/metadata.json"))
os.makedirs(f"{out}/ctrl", exist_ok=True)
kept = seen = 0
try:
    with tarfile.open(fileobj=sys.stdin.buffer, mode="r|gz") as tar:
        for m in tar:
            if not m.isfile():
                continue
            if "/MiPlo-B/" not in m.name:
                if "/MiPlo-WW/" in m.name:
                    break  # barley is first in the archive
                continue
            seen += 1
            name = os.path.basename(m.name)
            v = meta.get(name)
            if not v or v["label"] != "control":
                continue
            im = cv2.imdecode(np.frombuffer(tar.extractfile(m).read(), np.uint8), cv2.IMREAD_COLOR)
            if im is None:
                continue
            s = 2048 / max(im.shape[:2])
            im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            cv2.imwrite(f"{out}/ctrl/g{v['genotype']}_c{v['idx']}_{v['date']}_{name}", im, [cv2.IMWRITE_JPEG_QUALITY, 92])
            kept += 1
            if kept % 50 == 0:
                print(f"{seen} barley photos read, {kept} control kept", flush=True)
except (EOFError, tarfile.ReadError) as e:  # a single part ends mid-stream: expected
    print("stream ended:", type(e).__name__)
print(f"done: {seen} barley photos read, {kept} control kept", flush=True)
