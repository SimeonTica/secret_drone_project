#!/usr/bin/env bash
# v6 on one RunPod pod (2026-11-10): fine-tune of v4 e4, then fresh from COCO, both on the
# cleaned lists; then stop the pod (stopping keeps only a VOLUME disk; a pod without one loses
# /workspace on stop, which is why the pod waits for the PC to have the last checkpoint).
# The PC downloads and scores every checkpoint as it appears. After the last training the pod
# waits until the PC has the last checkpoint (it runs: touch /workspace/SYNCED_FINAL), at most
# WAIT_MIN minutes, then stops. Safety net: the pod stops after DEADLINE_H hours whatever happens
# (10 h x $0.89 = $8.90 of the $9.34 balance).
#
#   tmux new -d -s train 'bash /workspace/Drone_Secret_Project/scripts/pod_v6_chain.sh'
# Cap per run: CAP_FT / CAP_FRESH hours (4 / 8 fit an RTX 4090; 3 / 6 an RTX 5090).
# Stop everything now (stop rule hit, budget) and stop the pod:
#   bash /workspace/Drone_Secret_Project/scripts/pod_v6_chain.sh stop
set -u
cd /workspace/Drone_Secret_Project
export $(tr '\0' '\n' < /proc/1/environ | grep '^RUNPOD_' | xargs)
KEEP=/workspace/KEEP_POD_RUNNING
WAIT_MIN=${WAIT_MIN:-30}
DEADLINE_H=${DEADLINE_H:-10}
LOG=/workspace/chain.log
say() { echo "[chain] $(date '+%F %T') $*" | tee -a "$LOG"; }

stop_pod() {
    say "stopping pod $RUNPOD_POD_ID: $1"
    sync
    curl -s -H "Content-Type: application/json" -H "Authorization: Bearer $RUNPOD_API_KEY" \
        https://api.runpod.io/graphql \
        -d "{\"query\":\"mutation { podStop(input: {podId: \\\"$RUNPOD_POD_ID\\\"}) { id desiredStatus } }\"}" | tee -a "$LOG"
    runpodctl stop pod "$RUNPOD_POD_ID" 2>&1 | tee -a "$LOG"
}

if [ "${1:-}" = "stop" ]; then
    touch /workspace/CHAIN_STOP
    pkill -f pod_train.sh; pkill -f "third_party/DEIM/train.py"; sleep 10; pkill -9 -f "third_party/DEIM/train.py"
    stop_pod "stop requested"
    exit 0
fi

touch "$KEEP"                                   # pod_train.sh must not stop the pod itself
rm -f /workspace/SYNCED_FINAL /workspace/CHAIN_STOP
( sleep $((DEADLINE_H * 3600)); stop_pod "deadline of $DEADLINE_H h reached" ) &
say "deadline: pod stops at $(date -d "+$DEADLINE_H hours" '+%F %T') at the latest"
if [ -z "${ONLY_FRESH:-}" ]; then                # ONLY_FRESH=1: skip the fine-tune (restart of the fresh run)
    say "fine-tune v6_ft"
    CFG=detection/configs/deim/deim_dfine_s_v6_ft.yml INIT=outputs/deim_dfine_s_v4_16e/checkpoint0004.pth \
        MAX_HOURS=${CAP_FT:-4} bash scripts/pod_train.sh
fi
[ -e /workspace/CHAIN_STOP ] && exit 0
if [ -e /workspace/SKIP_FRESH ]; then
    say "SKIP_FRESH exists, no fresh run"
else
    say "fresh v6_fresh"
    CFG=detection/configs/deim/deim_dfine_s_v6_fresh.yml INIT=weights/deim_dfine_hgnetv2_s_coco_120e.pth \
        MAX_HOURS=${CAP_FRESH:-8} bash scripts/pod_train.sh
fi
[ -e /workspace/CHAIN_STOP ] && exit 0
if [ "$WAIT_MIN" -gt 0 ]; then
    say "training done; waiting up to $WAIT_MIN min for /workspace/SYNCED_FINAL"
    for i in $(seq $((WAIT_MIN * 6))); do [ -e /workspace/SYNCED_FINAL ] && break; sleep 10; done
fi
stop_pod "chain finished"
