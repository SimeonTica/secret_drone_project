"""One-off: the pseudo-label build of 2026-11-17 ran with India >= 0.3. The Opus check rejected 11 of 12 such India
boxes, so India boxes below 0.6 become ignore regions (neither fault nor no-fault)."""
import json, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from pv_common import PV
p = PV / "clean" / "pseudo" / "train.json"
items = json.load(open(p, encoding="utf-8")); moved = 0
for it in items:
    if it["src"] != "india":
        continue
    keep = []
    for b in it["boxes"]:
        if float(b["cls_orig"].split("_")[1]) < 0.6:
            it["ignore"].append({"poly": b["poly"], "reason": "pseudo_india_low_score"}); moved += 1
        else:
            keep.append(b)
    it["boxes"] = keep; it["negative"] = not keep
json.dump(items, open(p, "w", encoding="utf-8"))
print(f"India pseudo boxes moved to ignore: {moved}; India boxes left: {sum(len(i['boxes']) for i in items if i['src'] == 'india')}")
