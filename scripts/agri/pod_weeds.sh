#!/usr/bin/env bash
# Weed segmenter on a RunPod pod: install opencv, train (scripts/agri/train_weeds.py), then stop the pod.
# Data and code come from the PC:  .\scripts\copy_to_pod.ps1 -PodHost <ip> -Port <port> -Weeds
#
#   tmux new -s weeds 'bash /workspace/Drone_Secret_Project/scripts/agri/pod_weeds.sh'
#   follow: tail -f /workspace/Drone_Secret_Project/outputs/weeds_unet/train.log
#
# Without a volume disk /workspace is wiped on stop, so after training the script waits up to
# WAIT_MIN minutes (default 60) for /workspace/SYNCED_WEEDS. On the PC, copy the run, then touch it:
#   scp -P <port> -r root@<ip>:/workspace/Drone_Secret_Project/outputs/weeds_unet outputs/
#   ssh -p <port> root@<ip> touch /workspace/SYNCED_WEEDS
# Keep the pod running: touch /workspace/KEEP_POD_RUNNING. Extra train_weeds.py flags: ARGS="--epochs 40".
# Disease classifier: OUT=outputs/symptoms CMD="python scripts/agri/train_symptoms.py data/agri/symptom_dataset outputs/symptoms"
# Other job: OUT=outputs/weeds_fewshot CMD="python scripts/agri/fewshot_weeds.py outputs/weeds_unet/epoch_000.pth data/agri/weed_set outputs/weeds_fewshot"
set -u
cd /workspace/Drone_Secret_Project
export $(tr '\0' '\n' < /proc/1/environ | grep '^RUNPOD_' | xargs)  # SSH sessions lack the pod id / API key
OUT=${OUT:-outputs/weeds_unet}
CMD=${CMD:-python scripts/agri/train_weeds.py data/agri/weed_set $OUT ${ARGS:-}}
WAIT_MIN=${WAIT_MIN:-60}
mkdir -p "$OUT"
LOG=$OUT/train.log
ulimit -n 65536 2>/dev/null || ulimit -n "$(ulimit -Hn)"  # DataLoader workers run out of file descriptors at 1024
say() { echo "[pod_weeds] $(date '+%F %T') $*" | tee -a "$LOG"; }

export PIP_BREAK_SYSTEM_PACKAGES=1  # PEP 668 on RunPod images
python -m pip install -q opencv-python-headless timm >> "$LOG" 2>&1 || say "warning: opencv / timm install failed"
$CMD 2>&1 | tee -a "$OUT/stdout.log"
say "training exited with ${PIPESTATUS[0]}; waiting up to $WAIT_MIN min for /workspace/SYNCED_WEEDS"
for _ in $(seq "$WAIT_MIN"); do [ -e /workspace/SYNCED_WEEDS ] && break; sleep 60; done

[ -e /workspace/KEEP_POD_RUNNING ] && { say "KEEP_POD_RUNNING exists, pod keeps running"; exit 0; }
say "stopping pod $RUNPOD_POD_ID"
sync
curl -s -H "Content-Type: application/json" -H "Authorization: Bearer $RUNPOD_API_KEY" https://api.runpod.io/graphql \
    -d "{\"query\":\"mutation { podStop(input: {podId: \\\"$RUNPOD_POD_ID\\\"}) { id desiredStatus } }\"}" | tee -a "$LOG"
echo
runpodctl stop pod "$RUNPOD_POD_ID" 2>&1 | tee -a "$LOG"  # fallback if the API call did not work
