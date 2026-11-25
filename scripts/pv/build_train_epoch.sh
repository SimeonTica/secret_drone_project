#!/bin/bash
# Resumable: pseudo export (skips rendered PNGs) -> 10k synthetic frames -> train_epoch.json. Stop anytime, rerun later.
set -o pipefail
cd "$(dirname "$0")/../.."
PY=/c/Users/xoryt/.conda/envs/drone/python.exe
echo "== export pseudo $(date +%H:%M)"; $PY -X utf8 scripts/pv/export_coco.py --sets pseudo_train --resume 2>&1 | grep -v "note:" | tail -4 || exit 1
if [ ! -f data/pv/coco/synth_train.done ]; then
  echo "== synth $(date +%H:%M)"; $PY -X utf8 scripts/pv/synth_faults.py --n 10000 --workers 3 --preview 40 2>&1 | tail -3 || exit 1
  touch data/pv/coco/synth_train.done
fi
echo "== epoch list $(date +%H:%M)"; $PY -X utf8 scripts/pv/epoch_list.py data/pv/coco/train_all_pseudo.json data/pv/coco/synth_train.json \
  --hard data/pv/coco/hard_weights.json --synth-share 0.4 --pseudo-weight 0.2 --module-match bypass --out data/pv/coco/train_epoch.json || exit 1
echo "== done $(date +%H:%M)"
