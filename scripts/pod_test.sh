#!/usr/bin/env bash
# Short test on the pod: train $CFG from $INIT, score checkpoints on each val part, stop the pod.
#   tmux new -s train 'CFG=detection/configs/deim/deim_dfine_s_nature_test.yml bash scripts/pod_test.sh'
# Scores: start checkpoint, $EXTRA_CKPTS (space separated), this run's best_stg1 and last,
# on val_main / val_wisard / val_kios. Results in <output_dir>/per_part.txt.
# touch /workspace/KEEP_POD_RUNNING before it ends to keep the pod running.
set -u
cd /workspace/Drone_Secret_Project
export $(tr '\0' '\n' < /proc/1/environ | grep '^RUNPOD_' | xargs)
ulimit -n 65536 2>/dev/null || ulimit -n "$(ulimit -Hn)"

: "${CFG:?set CFG}"
INIT=${INIT:-outputs/deim_dfine_s_all_gpu/best_stg1.pth}
EXTRA_CKPTS=${EXTRA_CKPTS:-}
OUT=$(grep -m1 '^output_dir:' "$CFG" | awk '{print $2}')
KEEP=/workspace/KEEP_POD_RUNNING
had_keep=0; [ -e "$KEEP" ] && had_keep=1

touch "$KEEP"     # pod_train.sh then exits after training instead of stopping the pod
CFG=$CFG INIT=$INIT bash scripts/pod_train.sh

RES=$OUT/per_part.txt
echo "checkpoint | val part | AP AP50 AP_small (tile val)" > "$RES"
for ck in $INIT $EXTRA_CKPTS $OUT/best_stg1.pth $OUT/last.pth; do
    [ -f "$ck" ] || { echo "$ck | missing" >> "$RES"; continue; }
    for part in main wisard kios; do
        log=$OUT/eval_$(basename "$(dirname "$ck")")_$(basename "$ck" .pth)_$part.log
        python third_party/DEIM/train.py -c "$CFG" --test-only -r "$ck" \
            -u val_dataloader.dataset.ann_file=data/tiles_all/val_$part.json > "$log" 2>&1
        ap=$(grep -m1 "IoU=0.50:0.95 | area=   all | maxDets=100" "$log" | awk '{print $NF}')
        ap50=$(grep -m1 "IoU=0.50      | area=   all | maxDets=100" "$log" | awk '{print $NF}')
        aps=$(grep "IoU=0.50:0.95 | area= small | maxDets=100" "$log" | grep -m1 Precision | awk '{print $NF}')
        echo "$ck | $part | ${ap:-FAILED} ${ap50:-} ${aps:-}" | tee -a "$RES"
    done
done

[ $had_keep = 1 ] && { echo "KEEP existed before, pod keeps running"; exit 0; }
rm -f "$KEEP"
echo "stopping pod $RUNPOD_POD_ID in 60 s (Ctrl+C or touch $KEEP to cancel)"
sleep 60
[ -e "$KEEP" ] && exit 0
sync
curl -s -H "Content-Type: application/json" -H "Authorization: Bearer $RUNPOD_API_KEY" \
    https://api.runpod.io/graphql \
    -d "{\"query\":\"mutation { podStop(input: {podId: \\\"$RUNPOD_POD_ID\\\"}) { id desiredStatus } }\"}"
runpodctl stop pod "$RUNPOD_POD_ID"
