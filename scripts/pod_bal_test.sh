#!/usr/bin/env bash
# Balanced-mix test on the pod: train deim_dfine_s_bal_test.yml (2 epochs), then score each
# checkpoint on the KIOS and the WiSARD part of val separately, then stop the pod.
#   tmux new -s train 'bash scripts/pod_bal_test.sh'
# Results: outputs/deim_dfine_s_bal_test/per_part.txt (and per-run logs next to it).
set -u
cd /workspace/Drone_Secret_Project
export $(tr '\0' '\n' < /proc/1/environ | grep '^RUNPOD_' | xargs)
ulimit -n 65536 2>/dev/null || ulimit -n "$(ulimit -Hn)"

CFG=detection/configs/deim/deim_dfine_s_bal_test.yml
OUT=outputs/deim_dfine_s_bal_test
KEEP=/workspace/KEEP_POD_RUNNING

# pod_train.sh: trains (resuming after crashes); with $KEEP present it exits instead of stopping the pod
touch "$KEEP"
CFG=$CFG INIT=outputs/deim_dfine_s_all_gpu/best_stg1.pth bash scripts/pod_train.sh

RES=$OUT/per_part.txt
echo "checkpoint | part | AP AP50 AP_small (tile val)" > "$RES"
for ck in outputs/deim_dfine_s_all_gpu/best_stg1.pth \
          outputs/deim_dfine_s_all_lowlr/best_stg1.pth \
          $OUT/best_stg1.pth \
          $OUT/last.pth; do
    [ -f "$ck" ] || { echo "$ck | missing" >> "$RES"; continue; }
    for part in kios wisard; do
        log=$OUT/eval_$(basename "$(dirname "$ck")")_$(basename "$ck" .pth)_$part.log
        python third_party/DEIM/train.py -c "$CFG" --test-only -r "$ck" \
            -u val_dataloader.dataset.ann_file=data/tiles_all/val_$part.json > "$log" 2>&1
        ap=$(grep -m1 "IoU=0.50:0.95 | area=   all | maxDets=100" "$log" | awk '{print $NF}')
        ap50=$(grep -m1 "IoU=0.50      | area=   all | maxDets=100" "$log" | awk '{print $NF}')
        aps=$(grep -m1 "IoU=0.50:0.95 | area= small | maxDets=100" "$log" | grep Precision | awk '{print $NF}')
        echo "$ck | $part | ${ap:-FAILED} ${ap50:-} ${aps:-}" | tee -a "$RES"
    done
done

rm -f "$KEEP"
echo "stopping pod $RUNPOD_POD_ID in 60 s (Ctrl+C or touch $KEEP to cancel)"
sleep 60
[ -e "$KEEP" ] && exit 0
sync
curl -s -H "Content-Type: application/json" -H "Authorization: Bearer $RUNPOD_API_KEY" \
    https://api.runpod.io/graphql \
    -d "{\"query\":\"mutation { podStop(input: {podId: \\\"$RUNPOD_POD_ID\\\"}) { id desiredStatus } }\"}"
runpodctl stop pod "$RUNPOD_POD_ID"
