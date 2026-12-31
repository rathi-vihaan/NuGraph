#!/usr/bin/env bash
# smoke_test.sh — quick single-GPU check that the full training command will
# run without crashing.
#
# The test uses the same flags as the production sbatch command
# (see scripts/train_batch_command_example), but on a small mini-dataset and
# with a few batches/epochs:
#   --semantic --filter --event --instance --particle-loss --optical --featext
#   --batch-size 8 --shuffle random --num-workers 8
#
# Usage (on a compute node with a GPU allocated):
#   cd /net/projects2/fermi2526/clinic-2026-fermi-neutrino-$USER/external/nugraph
#   bash experimental/smoke_test.sh [--device N] [--cpu]
#
# By default the first visible GPU (device 0) is used if nvidia-smi sees one;
# pass --cpu to force CPU. Prints PASS / FAIL, with the log tail on failure.
#
# Not covered: multi-GPU DDP and the Slurm requeue/signal handling in
# train_batch.sh. A single GPU cannot exercise those.

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCRIPT="$REPO_DIR/experimental/train_single.py"
MINI_SCRIPT="$REPO_DIR/experimental/make_mini_dataset.py"
MINI_DATA="/net/projects2/fermi2526/data/nugraph3-mini-smoke.gnn.h5"
LOG_ROOT="/net/projects2/fermi2526/logs/vihaan/clinic-smoke"
DEVICE=""
FORCE_CPU=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --device) DEVICE="$2"; shift 2 ;;
        --device=*) DEVICE="${1#*=}"; shift ;;
        --cpu) FORCE_CPU=1; shift ;;
        *) echo "Unknown arg: $1" >&2; exit 1 ;;
    esac
done

# default to GPU 0 when a GPU is available
if [[ $FORCE_CPU -eq 1 ]]; then
    DEVICE=""
elif [[ -z "$DEVICE" ]] && nvidia-smi -L >/dev/null 2>&1; then
    DEVICE=0
fi
DEVICE_ARG=""
[[ -n "$DEVICE" ]] && DEVICE_ARG="--device $DEVICE"
if [[ -n "$DEVICE" ]]; then echo ">>> Device: GPU $DEVICE"; else echo ">>> Device: CPU"; fi

export NUGRAPH_DIR="$REPO_DIR"
source /etc/profile.d/conda.sh
source /net/projects2/fermi2526/setup-env.sh
ulimit -n 65536 2>/dev/null || true   # matches train_batch.sh (many dataloader workers)
cd "$REPO_DIR"

# ── Step 0: create mini-dataset if missing ────────────────────────────────────
if [[ ! -f "$MINI_DATA" ]]; then
    echo ">>> Creating mini-dataset at $MINI_DATA ..."
    python "$MINI_SCRIPT" --dst "$MINI_DATA" --n-train 60 --n-val 20 --n-test 20
else
    echo ">>> Mini-dataset already exists at $MINI_DATA"
fi

# ── helpers ───────────────────────────────────────────────────────────────────
PASS=0; FAIL=0; RESULTS=()

# run_test LABEL [extra train_single.py args...]
run_test() {
    local label="$1"; shift
    local logdir="$LOG_ROOT/$label"
    mkdir -p "$logdir"
    local logfile="$logdir/out.log"

    echo -n "  [$label] ... "
    if NUGRAPH_RUN_DIR="$logdir/run" NUGRAPH_LOG="$logdir/tb" \
       python "$SCRIPT" $DEVICE_ARG "$@" >"$logfile" 2>&1 \
       && ! grep -qiE "loss.*(nan|inf)\b|Traceback" "$logfile"; then
        echo "PASS"
        PASS=$((PASS+1))
        RESULTS+=("PASS  $label")
    else
        echo "FAIL  (see $logfile)"
        FAIL=$((FAIL+1))
        RESULTS+=("FAIL  $label")
        echo "      --- last 20 lines ---"
        tail -20 "$logfile" | sed 's/^/      /'
        echo "      ---------------------"
    fi
}

# Flags identical to the production command, except data path, name/version,
# and shortened epochs/batches.
FULL_FLAGS=(
    --data-path "$MINI_DATA"
    --name test-run --version smoke
    --semantic --filter --event --instance --particle-loss
    --optical --featext --in-feats 12
    --batch-size 8 --shuffle random --num-workers 8
)
SHORT_RUN=(--epochs 2 --limit_train_batches 5 --limit_val_batches 2)

# ── Test matrix ───────────────────────────────────────────────────────────────
echo ""
echo "=== Full production flag set ==="
run_test "full_command" "${FULL_FLAGS[@]}" "${SHORT_RUN[@]}"

echo ""
echo "=== Regression: hit-less true particles in ObjConLoss ==="
echo -n "  [obj_con_loss_empty_particle] ... "
if python "$REPO_DIR/experimental/test_obj_con_loss.py" >"$LOG_ROOT/obj_con_loss.log" 2>&1; then
    echo "PASS"; PASS=$((PASS+1)); RESULTS+=("PASS  obj_con_loss_empty_particle")
else
    echo "FAIL  (see $LOG_ROOT/obj_con_loss.log)"; FAIL=$((FAIL+1)); RESULTS+=("FAIL  obj_con_loss_empty_particle")
    tail -10 "$LOG_ROOT/obj_con_loss.log" | sed 's/^/      /'
fi

# ── Summary ───────────────────────────────────────────────────────────────────
echo ""
echo "════════════════════════════════"
echo " Results: $PASS passed, $FAIL failed"
echo "════════════════════════════════"
for r in "${RESULTS[@]}"; do echo "  $r"; done
echo ""
[[ $FAIL -eq 0 ]] && exit 0 || exit 1
