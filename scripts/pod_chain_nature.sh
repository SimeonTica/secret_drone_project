#!/usr/bin/env bash
# One-off: when pod_bal_test.sh reaches its 60 s stop countdown, cancel the stop and start the nature test.
until grep -q "^stopping pod" /workspace/bal_test.log 2>/dev/null; do sleep 10; done
touch /workspace/KEEP_POD_RUNNING
while tmux has-session -t train 2>/dev/null; do sleep 10; done
rm -f /workspace/KEEP_POD_RUNNING
cd /workspace/Drone_Secret_Project
tmux new -d -s train "CFG=detection/configs/deim/deim_dfine_s_nature_test.yml EXTRA_CKPTS='outputs/deim_dfine_s_all_lowlr/best_stg1.pth outputs/deim_dfine_s_bal_test/best_stg1.pth outputs/deim_dfine_s_bal_test/last.pth' bash scripts/pod_test.sh 2>&1 | tee /workspace/nature_test.log"
echo "nature test started $(date)"
