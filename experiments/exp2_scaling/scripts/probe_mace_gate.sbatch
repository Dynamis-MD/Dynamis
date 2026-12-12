#!/bin/bash
# ---------------------------------------------------------------------------
# MACE preflight verification gates (submit via scripts/sbatch_submit.sh):
#
#   parity       (1 node, --test):  dynamis_model/tests/mace/test_mace_model.py
#   ceiling      (1 node):          1-GPU HBM ceiling for MACE-MP on Li3PO4
#   mnnvl        (2 nodes):         verify MNNVL GPUDirect Fabric vs NCCL
#   li3po4-gate  (1 node, --test):  Li3PO4 32K & 1.01M (W=1,4) end-to-end gate
#
# Usage:
#   scripts/sbatch_submit.sh --test --time=00:15:00 --job-name=mace-parity scripts/probe_mace_gate.sbatch parity
#   scripts/sbatch_submit.sh --time=00:30:00 --job-name=mace-ceiling scripts/probe_mace_gate.sbatch ceiling
#   scripts/sbatch_submit.sh --nodes=2 --segment=2 --time=00:15:00 --job-name=mace-mnnvl scripts/probe_mace_gate.sbatch mnnvl
#   scripts/sbatch_submit.sh --test --time=00:20:00 --job-name=mace-gate scripts/probe_mace_gate.sbatch li3po4-gate
# ---------------------------------------------------------------------------
#SBATCH --job-name=mace-probe
#SBATCH --time=00:30:00

set -uo pipefail

_S="${EXP2_SCRIPTS_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
# shellcheck source=/dev/null
source "$_S/_lib.sh"

exp2_check_venv
exp2_export_runtime
export MACE_CACHE="${EXP2_MACE_CACHE:-$HOME/.cache/mace}"

MODE="${1:-ceiling}"
FAMILY="${EXP2_MACE_FAMILY:-mp}"
MODEL="${EXP2_MACE_MODEL:-medium-mpa-0}"
CUEQ_FLAG="--enable-cueq"
[ "${EXP2_ENABLE_CUEQ:-1}" = "0" ] && CUEQ_FLAG="--no-enable-cueq"

# All MACE gates below run on li3po4; see EXPERIMENT_PLAN.md section 3.2.
DATA_DIR="${EXP2_DATA_DIR:-$EXP2_DATASETS_ROOT/li3po4}"
RESULTS_DIR="${EXP2_RESULTS_DIR:-$EXP_DIR/results_mace_li3po4}"
PROBE_DIR="$RESULTS_DIR/probes"
mkdir -p "$PROBE_DIR"

echo "=========================================================================="
echo " exp2_scaling MACE probe gate: MODE=$MODE"
echo "   nodes    : ${SLURM_NNODES:-1}   nodelist: ${SLURM_JOB_NODELIST:-local}"
echo "   venv     : $VENV"
echo "   model    : mace/$FAMILY/$MODEL   cueq: ${EXP2_ENABLE_CUEQ:-1}"
echo "   data_dir : $DATA_DIR"
echo "=========================================================================="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

# li3po4_*.xyz carries momenta in amu*A/fs rather than ASE units; without
# --resample-velocities the trajectory starts at ~2.9 K instead of 300 K.
COMMON_ARGS=(--mace-family "$FAMILY" --mace-model "$MODEL" "$CUEQ_FLAG"
             --exchanger gpudirect --cutoff-angstrom 6.0 --ghost-buffer-angstrom 0.5
             --rebalance-interval 1000 --scalable-halo --resample-velocities)

case "$MODE" in
  parity)
    echo "=== Running distributed MACE parity tests (W=2) ==="
    cd "$REPO_ROOT"
    "$TORCHRUN" --standalone --nproc_per_node=2 -m pytest -v -s dynamis_model/tests/mace/test_mace_model.py
    ;;

  ceiling)
    exp2_require_dataset li3po4 "$DATA_DIR"
    echo "=== Probing 1-GPU HBM ceiling for MACE-MP $MODEL (Li3PO4) ==="
    for sz in li3po4_32032.xyz li3po4_60928.xyz li3po4_126720.xyz li3po4_256256.xyz; do
        echo "--- probe: $MODEL $sz W=1 ---"
        timeout --signal=TERM --kill-after=30 600 \
            "$TORCHRUN" --standalone --nproc_per_node=1 \
            "$EXP_DIR/drivers/run_mace_scaling.py" \
            --input "$DATA_DIR/$sz" "${COMMON_ARGS[@]}" \
            --study baseline --tag ceiling \
            --warmup-steps 3 --timed-steps 10 --output-dir "$PROBE_DIR" || true
    done
    ;;

  mnnvl)
    exp2_require_dataset li3po4 "$DATA_DIR"
    NNODES="${SLURM_NNODES:-2}"
    GPN="${EXP2_GPUS_PER_NODE:-4}"
    MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)"
    MASTER_PORT="${EXP2_MASTER_PORT:-29521}"
    XYZ="$DATA_DIR/li3po4_60928.xyz"

    echo "=== Checking CUDA Fabric capability + IMEX across $NNODES nodes ($SLURM_JOB_NODELIST) ==="
    unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK
    srun --ntasks="$NNODES" --ntasks-per-node=1 --cpus-per-task=32 --cpu-bind=none "$PY" -c '
import socket, torch, dynamis_model
from dynamis_model import FeatureExchanger
print(socket.gethostname(), "gpus=", torch.cuda.device_count(),
      "supports_fabric=", FeatureExchanger.supports_fabric_handles(0), flush=True)
'

    for exch in gpudirect nccl; do
        echo "=== 2-node MACE test: exchanger=$exch model=$MODEL ==="
        if [ "$exch" = "nccl" ]; then PORT=$(( MASTER_PORT + 1 )); else PORT="$MASTER_PORT"; fi
        timeout --signal=TERM --kill-after=30 600 \
            srun --ntasks="$NNODES" --ntasks-per-node=1 --cpus-per-task=32 --cpu-bind=none \
            "$TORCHRUN" --nnodes="$NNODES" --nproc-per-node="$GPN" \
                --rdzv-backend=c10d --rdzv-endpoint="${MASTER_ADDR}:${PORT}" \
                --rdzv-id="${SLURM_JOB_ID}_${exch}" \
                "$EXP_DIR/drivers/run_mace_scaling.py" \
                --input "$XYZ" --mace-family "$FAMILY" --mace-model "$MODEL" "$CUEQ_FLAG" \
                --exchanger "$exch" --cutoff-angstrom 6.0 --ghost-buffer-angstrom 0.5 \
                --rebalance-interval 1000 --scalable-halo --resample-velocities \
                --study baseline --tag "mnnvl_${exch}" \
                --warmup-steps 5 --timed-steps 15 --output-dir "$PROBE_DIR" || echo "FAILED: $exch (rc=$?)"
    done
    ;;

  li3po4-gate)
    exp2_require_dataset li3po4 "$DATA_DIR"
    echo "=== Gate 1: test_mace_model.py ==="
    (cd "$REPO_ROOT" && "$PY" -m pytest -v dynamis_model/tests/mace/test_mace_model.py)

    for spec in \
      "li3po4_32032.xyz:1:gate_li3po4_32k" \
      "li3po4_32032.xyz:4:gate_li3po4_32k" \
      "li3po4_1010240.xyz:4:gate_li3po4_1m"; do
        IFS=':' read -r xyz_base ngpu tag <<< "$spec"
        echo "=== Gate 2 probe: $xyz_base W=$ngpu ($tag) ==="
        "$TORCHRUN" --standalone --nproc_per_node="$ngpu" \
            "$EXP_DIR/drivers/run_mace_scaling.py" \
            --input "$DATA_DIR/$xyz_base" "${COMMON_ARGS[@]}" \
            --study baseline --tag "$tag" \
            --warmup-steps 5 --timed-steps 10 \
            --output-dir "$PROBE_DIR" || true
    done
    ;;

  *)
    echo "Unknown probe mode: $MODE (expected parity | ceiling | mnnvl | li3po4-gate)" >&2
    exit 2
    ;;
esac

echo
echo "=== Probe summary ==="
"$PY" - "$PROBE_DIR" <<'PY'
import json, pathlib, sys
for p in sorted(pathlib.Path(sys.argv[1]).rglob("result.json")):
    d = json.loads(p.read_text())
    metrics = d.get("metrics") or {}
    print(f"  {d.get('run_id', p.parent.name):65s} status={str(d.get('status')):7s} "
          f"fabric={str(d.get('use_fabric')):5s} cueq={str(metrics.get('enable_cueq')):5s} "
          f"sps={str(d.get('steps_per_sec'))[:7]:7s} "
          f"peakMB={str(d.get('peak_mem_mb_max'))[:8]:8s} "
          f"T={str(d.get('mean_temperature_k'))[:6]:6s}")
PY
