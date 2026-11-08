#!/usr/bin/env bash
# Train on a rented GPU machine (RunPod pod, Vultr server, ...). On a crash or hang, resume from
# last.pth (up to MAX_RESTARTS times). With more than one GPU it launches DEIM through torchrun
# (one process per GPU; total_batch_size is split between them).
# When training has finished, or keeps failing:
#   RunPod: STOP the pod (keeps /workspace; a stopped pod costs only its storage).
#   elsewhere: run $STOP_CMD if set, otherwise nothing. Vultr bills a powered-off server like a
#     running one: only destroying it ends the bill, so download the results first, then destroy.
#
# Run from the repo (wherever it is) inside tmux, so it survives the SSH connection dropping:
#   tmux new -s train 'bash scripts/vultr_train.sh'
# (scripts/pod_train.sh is the RunPod-only version, with /workspace paths.)
#   detach: Ctrl+B then D      reattach: tmux attach -t train
#   follow from anywhere:  tail -f outputs/<output_dir of the config>/train.log
#
# Started again while a training is running, it takes over watching that process instead of
# starting a second one. Without a running training it resumes from last.pth if one exists.
# Keep the machine running after training:  touch KEEP_POD_RUNNING   (in the repo folder)
#
# Settings (environment variables):
#   CFG           config            (default: detection/configs/deim/deim_dfine_s_all_gpu.yml)
#   INIT          starting weights for a new run (default: outputs/deim_dfine_s_kios_32e/best_stg1.pth)
#   OUT           output folder     (default: output_dir from the config file)
# Example, second fine-tune:
#   tmux new -s train 'CFG=detection/configs/deim/deim_dfine_s_all_gpu_lowlr.yml INIT=outputs/deim_dfine_s_all_gpu/best_stg1.pth bash scripts/vultr_train.sh'
#   (the variables go INSIDE the quotes: tmux does not pass the caller's environment to the session)
#   STOP_CMD      command to run when done, on machines that are not RunPod (default: none)
#   HANG_MIN      minutes without a new log line before the run counts as hung (default 30)
#   MAX_RESTARTS  automatic resumes after a crash or hang (default 3)
#   MAX_HOURS     hard limit for the whole script, 0 = none (default 0)
set -u
cd "$(dirname "$(readlink -f "$0")")/.."          # the repo folder

# On RunPod, SSH sessions don't inherit the pod's RUNPOD_* variables (pod id, API key); PID 1 has them.
export $(tr '\0' '\n' < /proc/1/environ 2>/dev/null | grep '^RUNPOD_' | xargs) 2>/dev/null
RUNPOD_POD_ID=${RUNPOD_POD_ID:-}
STOP_CMD=${STOP_CMD:-}
NGPU=$(nvidia-smi -L 2>/dev/null | grep -c '^GPU')

CFG=${CFG:-detection/configs/deim/deim_dfine_s_all_gpu.yml}
INIT=${INIT:-outputs/deim_dfine_s_kios_32e/best_stg1.pth}     # starting weights (-t) for a new run
# output_dir as set in the config file itself (each of our configs sets it)
OUT=${OUT:-$(sed -n 's|^output_dir:[[:space:]]*\(\./\)\{0,1\}\([^[:space:]#]*\).*|\2|p' "$CFG" | head -1)}
[ -n "$OUT" ] || { echo "no output_dir in $CFG, set OUT=..."; exit 1; }
HANG_MIN=${HANG_MIN:-30}
MAX_RESTARTS=${MAX_RESTARTS:-3}
MAX_HOURS=${MAX_HOURS:-0}
LOG=$OUT/train.log
KEEP=$PWD/KEEP_POD_RUNNING
mkdir -p "$OUT"
# The DataLoader workers pass tensors through file descriptors; the default limit (1024) runs out
# ("RuntimeError: received 0 items of ancdata").
ulimit -n 65536 2>/dev/null || ulimit -n "$(ulimit -Hn)"

say() { echo "[pod_train] $(date '+%F %T') $*" | tee -a "$LOG"; }

stop_pod() {
    say "$1"
    if [ -e "$KEEP" ]; then say "$KEEP exists, machine keeps running"; exit 0; fi
    sync
    if [ -z "$RUNPOD_POD_ID" ]; then
        if [ -n "$STOP_CMD" ]; then say "running STOP_CMD: $STOP_CMD"; bash -c "$STOP_CMD" 2>&1 | tee -a "$LOG"
        else say "not on RunPod and no STOP_CMD: nothing stopped. Download $OUT, then destroy the server."; fi
        exit 0
    fi
    say "stopping pod $RUNPOD_POD_ID in 60 s (Ctrl+C or touch $KEEP to cancel)"
    sleep 60
    [ -e "$KEEP" ] && exit 0
    curl -s -H "Content-Type: application/json" -H "Authorization: Bearer $RUNPOD_API_KEY" \
        https://api.runpod.io/graphql \
        -d "{\"query\":\"mutation { podStop(input: {podId: \\\"$RUNPOD_POD_ID\\\"}) { id desiredStatus } }\"}" \
        | tee -a "$LOG"
    echo
    # Fallback if the API call did not work
    runpodctl stop pod "$RUNPOD_POD_ID" 2>&1 | tee -a "$LOG"
    exit 0
}

# DEIM is not in git (third_party/); patches/ holds our changes to it.
for p in patches/deim_*.patch; do
    if (cd third_party/DEIM && git apply --check "../../$p" 2>/dev/null); then
        (cd third_party/DEIM && git apply "../../$p") && say "applied $p"
    fi
done

if ! python -c "import faster_coco_eval, calflops, transformers, scipy, yaml, tensorboard" 2>/dev/null; then
    say "installing requirements"
    # RunPod images mark the system Python as "externally managed" (PEP 668); it is the pod's
    # only Python, so installing into it is fine.
    export PIP_BREAK_SYSTEM_PACKAGES=1
    python -m pip install -q -r third_party/DEIM/requirements.txt >> "$LOG" 2>&1 \
        || stop_pod "pip install of DEIM's requirements failed"
    # Ours are not needed for training (mlflow wants to replace Debian's blinker, which pip
    # cannot uninstall, hence --ignore-installed), so a failure here is only a warning.
    python -m pip install -q --ignore-installed blinker -r detection/requirements.txt >> "$LOG" 2>&1 \
        || say "warning: detection/requirements.txt did not install fully"
fi
python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" \
    || stop_pod "no CUDA GPU visible to PyTorch"

T0=$(date +%s)
restarts=0
while true; do
    PID=$(pgrep -o -f "third_party/DEIM/train.py -c")   # -o: the oldest = python / torchrun itself, not its workers
    if [ -n "$PID" ]; then
        say "training already running (pid $PID), watching it"
    else
        if [ -f "$OUT/last.pth" ]; then START=(-r "$OUT/last.pth"); else START=(-t "$INIT"); fi
        say "starting training: $CFG ${START[*]}"
        if [ "$NGPU" -gt 1 ]; then LAUNCH=(torchrun --nproc_per_node="$NGPU" --master_port=29511); else LAUNCH=(python); fi
        say "launcher: ${LAUNCH[*]} ($NGPU GPU)"
        PYTHONUNBUFFERED=1 "${LAUNCH[@]}" third_party/DEIM/train.py -c "$CFG" --use-amp --seed 0 "${START[@]}" >> "$LOG" 2>&1 &
        PID=$!
    fi

    # Watchdog: a crash ends the process; a hang (dead dataloader, stuck CUDA ...) only stops the log.
    reason=""
    while kill -0 "$PID" 2>/dev/null; do
        sleep 60
        idle=$(( ($(date +%s) - $(stat -c %Y "$LOG")) / 60 ))
        if [ "$idle" -ge "$HANG_MIN" ]; then
            reason="no log output for $idle min (hung)"
            kill "$PID"; sleep 20; kill -9 "$PID" 2>/dev/null
        fi
        if [ "$MAX_HOURS" != 0 ] && [ $(( $(date +%s) - T0 )) -ge $(( MAX_HOURS * 3600 )) ]; then
            kill "$PID"; sleep 20; kill -9 "$PID" 2>/dev/null
            stop_pod "MAX_HOURS=$MAX_HOURS reached, training killed"
        fi
    done
    sleep 5

    # DEIM prints "Training time ..." as its very last line after the final epoch.
    if tail -n 50 "$LOG" | grep -q "^Training time"; then stop_pod "training finished"; fi

    restarts=$((restarts + 1))
    if [ "$restarts" -gt "$MAX_RESTARTS" ]; then
        stop_pod "training failed ${reason:-(crashed)}, $MAX_RESTARTS resumes used up, see $LOG"
    fi
    say "training stopped ${reason:-(crashed)}; resume $restarts of $MAX_RESTARTS from last.pth in 30 s"
    sleep 30
done
