"""Claude as a second voter next to the symptom classifier, on the independent test sets (eval_public.py).

For --per-class photos per (set, class) (random, seed 0): classifier answer (crop's classes only) and Claude's answer,
given the same photo, the crop and the same class list (+ "unknown"). Claude does not see the classifier's answer.
Claude answers are cached in --cache (JSONL), so a rerun only pays for photos not asked yet.

Per class: classifier recall, Claude recall, share where both agree, accuracy when they agree, share sent to a
person (they disagree, or Claude says unknown). "<crop>__diseased": anything but healthy counts as right.

Needs ANTHROPIC_API_KEY. --dry-run: sample + classifier only, prints one prompt, no API calls.
Usage: python scripts/agri/claude_vote.py outputs/symptoms_gen2/convnext/epoch_004.pth [--per-class 30]
"""
import argparse
import base64
import collections
import concurrent.futures as cf
import json
import os
import random
import shutil
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
import eval_public as E  # noqa: E402
import train_symptoms as T  # noqa: E402

MODEL = "claude-opus-5-5"
SYSTEM = ("You are an experienced field agronomist. You get one field photo of a crop (the crop is known) and a list of "
          "possible diagnoses. Pick the single diagnosis that best matches what is visible. Answer 'unknown' if none of "
          "them fits or the photo does not show enough to decide.")


def classifier(ck, items, dev):
    c = torch.load(ck, map_location="cpu", weights_only=False)
    classes = c["classes"]
    m = T.timm.create_model(c["arch"], pretrained=False, num_classes=len(classes))
    m.load_state_dict(c["model"])
    m = m.to(dev).eval()
    out = []
    for it in items:
        idx = [i for i, k in enumerate(classes) if k.startswith(it["crop"] + "__")]
        x = ((T.plain(T.read_rgb(it["file"]), 224) / 255 - T.MEAN) / T.STD).transpose(2, 0, 1)[None]
        with torch.no_grad():
            p = torch.softmax(m(torch.from_numpy(np.ascontiguousarray(x)).to(dev)).float()[0, idx], 0).cpu().numpy()
        out.append((classes[idx[p.argmax()]].split("__")[1], float(p.max())))
    return out, classes


def ask(client, it, options):
    data = base64.standard_b64encode(open(it["file"], "rb").read()).decode()
    text = (f"Crop: {it['crop']}.\nPossible diagnoses: " + ", ".join(options) +
            ", unknown.\nWhich one does this photo show?")
    r = client.beta.messages.create(
        model=MODEL, max_tokens=4000, system=SYSTEM,
        betas=["server-side-fallback-2026-07-01"], fallbacks="default",
        thinking={"type": "adaptive"}, output_config={"effort": "medium", "format": {"type": "json_schema", "schema": {
            "type": "object", "additionalProperties": False, "required": ["diagnosis", "confidence"],
            "properties": {"diagnosis": {"type": "string", "enum": options + ["unknown"]},
                           "confidence": {"type": "string", "enum": ["low", "medium", "high"]}}}}},
        messages=[{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}},
            {"type": "text", "text": text}]}])
    if r.stop_reason == "refusal":
        return {"diagnosis": "refused", "confidence": "low"}
    texts = [b.text for b in r.content if b.type == "text"]
    ans = json.loads(texts[-1])
    ans["usage"] = [r.usage.input_tokens, r.usage.output_tokens]
    return ans


def right(cls_name, pred):
    return pred not in ("healthy", "unknown", "refused") if cls_name == "diseased" else pred == cls_name


def main(a):
    rng = random.Random(0)
    items = []
    for st, cls, files in E.sets():
        crop, name = cls.split("__")
        items += [{"set": st, "class": cls, "crop": crop, "name": name, "file": f}
                  for f in rng.sample(files, min(a.per_class, len(files)))]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    preds, classes = classifier(a.checkpoint, items, dev)
    opts = {cr: [k.split("__")[1] for k in classes if k.startswith(cr + "__")] for cr in {it["crop"] for it in items}}
    for it, (p, conf) in zip(items, preds):
        it["clf"], it["clf_conf"] = p, round(conf, 3)
    print(f"{len(items)} photos, {len({(i['set'], i['class']) for i in items})} test classes", flush=True)
    if a.dry_run:
        it = items[0]
        print(SYSTEM, "\n", f"Crop: {it['crop']}.\nPossible diagnoses: " + ", ".join(opts[it["crop"]]) + ", unknown.")
        return
    if a.export:  # blind copies for answering by hand (Claude Code session): id + crop in the name, key kept apart
        os.makedirs(a.export, exist_ok=True)
        rng.shuffle(items)
        for i, it in enumerate(items):
            it["id"] = f"{i:04d}"
            shutil.copy(it["file"], f"{a.export}/{it['id']}_{it['crop']}.jpg")
        json.dump(items, open(a.export + "_key.json", "w"), indent=0)
        json.dump(opts, open(f"{a.export}/options.json", "w"))
        print(f"exported {len(items)} photos to {a.export}", flush=True)
        return

    done = {}
    if a.answers:  # {"id", "diagnosis", "confidence"} per line, matched to photos through the export key
        key = {it["id"]: it["file"] for it in json.load(open(a.answers_key))}
        for line in open(a.answers):
            r = json.loads(line)
            done[key[r["id"]]] = r
        items = [it for it in items if it["file"] in done]
    elif os.path.exists(a.cache):
        for line in open(a.cache):
            r = json.loads(line)
            done[r["file"]] = r["claude"]
    todo = [it for it in items if it["file"] not in done]
    if todo:
        import anthropic
        client = anthropic.Anthropic(max_retries=5)
    print(f"asking Claude about {len(todo)} photos ({len(items) - len(todo)} cached)", flush=True)
    with open(a.cache, "a") as log, cf.ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(ask, client, it, opts[it["crop"]]): it for it in todo}
        for n, f in enumerate(cf.as_completed(futs), 1):
            it = futs[f]
            try:
                done[it["file"]] = f.result()
            except Exception as e:  # noqa: BLE001  one failed photo must not stop the run; rerun retries it
                print(f"  failed {it['file']}: {str(e)[:120]}", flush=True)
                continue
            log.write(json.dumps({"file": it["file"], "claude": done[it["file"]]}) + "\n")
            log.flush()
            if n % 50 == 0:
                print(f"  {n}/{len(todo)}", flush=True)

    rows, tot = [], collections.Counter()
    by = collections.defaultdict(list)
    for it in items:
        if it["file"] in done:
            by[(it["set"], it["class"])].append((it, done[it["file"]]["diagnosis"]))
    print(f"\n{'set':14s} {'class':34s}   n  clf  claude agree  right|agree  to_person")
    for (st, cls), lst in sorted(by.items()):
        name = cls.split("__")[1]
        c = collections.Counter()
        for it, cl in lst:
            agree = (it["clf"] == cl) or (name == "diseased" and right(name, it["clf"]) and right(name, cl))
            c["n"] += 1
            c["clf"] += right(name, it["clf"])
            c["claude"] += right(name, cl)
            c["agree"] += agree
            c["agree_right"] += agree and right(name, it["clf"])
            c["unknown"] += cl in ("unknown", "refused")
        tot.update(c)
        row = {"set": st, "class": cls, "n": c["n"], "clf": c["clf"] / c["n"], "claude": c["claude"] / c["n"],
               "agree": c["agree"] / c["n"], "right_when_agree": c["agree_right"] / max(1, c["agree"]),
               "to_person": 1 - c["agree"] / c["n"], "claude_unknown": c["unknown"] / c["n"],
               "claude_called": dict(collections.Counter(cl for _, cl in lst).most_common(4))}
        rows.append(row)
        print(f"{st:14s} {cls:34s} {c['n']:3d}  {row['clf']:.2f}  {row['claude']:.2f}   {row['agree']:.2f}   "
              f"{row['right_when_agree']:.2f}        {row['to_person']:.2f}   claude called {row['claude_called']}")
    mean = {k: round(float(np.mean([r[k] for r in rows])), 3)
            for k in ("clf", "claude", "agree", "right_when_agree", "to_person")}
    print("\nmean over test classes:", mean)
    print("pooled over photos: right when agree "
          f"{tot['agree_right'] / max(1, tot['agree']):.3f}, sent to person {1 - tot['agree'] / tot['n']:.3f}")
    json.dump({"checkpoint": a.checkpoint, "model": MODEL, "mean": mean, "rows": rows}, open(a.save, "w"), indent=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("--per-class", type=int, default=30)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--cache", default="outputs/symptoms_gen2/claude_answers.jsonl")
    p.add_argument("--save", default="outputs/symptoms_gen2/claude_vote.json")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--export", default="", help="write blind copies here (+ <dir>_key.json) and stop")
    p.add_argument("--answers", default="", help="JSONL of hand answers {id, diagnosis, confidence}: score these")
    p.add_argument("--answers-key", default="", help="the <dir>_key.json written by --export")
    main(p.parse_args())
