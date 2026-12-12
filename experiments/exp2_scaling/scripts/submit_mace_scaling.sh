#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Matrix enumerator & Slurm submitter for MACE exp2_scaling (1..32 GB200 GPUs).
#
# Dataset (downloaded via experiments/exp_datasets/scripts/download_zenodo.sh):
#
#   --dataset li3po4  (default)
#     MACE-MP medium-mpa-0 (e3nn + CuEquivariance) on crystalline Li3PO4:
#     weak32k (32K -> 1.01M), strong1m, strong61k. See EXPERIMENT_PLAN.md 3.2.
#
# Usage:
#   scripts/submit_mace_scaling.sh --dry-run --study all
#   scripts/submit_mace_scaling.sh --study weak
#   scripts/submit_mace_scaling.sh --study strong61k --nodes-only 2
#   scripts/submit_mace_scaling.sh --study strong1m --nodes-only 8   # resume a gap
# ---------------------------------------------------------------------------
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=/dev/null
source "$SCRIPT_DIR/_lib.sh"

DATASET="li3po4"
STUDY="all"
FAMILY="mp"
MODEL_SEL=""
EXCHANGER="gpudirect"
CUEQ=""
HEAD=""
NODES_ONLY=""
DRY_RUN=0
WU=10
TD=50

while [ $# -gt 0 ]; do
    case "$1" in
        --dataset)     DATASET="$2"; shift 2 ;;
        --study)       STUDY="$2"; shift 2 ;;
        --family)      FAMILY="$2"; shift 2 ;;
        --model)       MODEL_SEL="$2"; shift 2 ;;
        --exchanger)   EXCHANGER="$2"; shift 2 ;;
        --enable-cueq) CUEQ="$2"; shift 2 ;;
        --head-name)   HEAD="$2"; shift 2 ;;
        --nodes-only)  NODES_ONLY="$2"; shift 2 ;;
        --warmup)      WU="$2"; shift 2 ;;
        --timed)       TD="$2"; shift 2 ;;
        --dry-run)     DRY_RUN=1; shift ;;
        -h|--help)
            sed -n '2,17p' "$0"; exit 0 ;;
        *)
            echo "Unknown arg: $1" >&2; exit 2 ;;
    esac
done

case "$DATASET" in
    li3po4) ;;
    *) echo "Invalid --dataset: $DATASET (expected li3po4)" >&2; exit 2 ;;
esac

case "$FAMILY" in
    mp|off|omol|polar) ;;
    *) echo "Invalid --family: $FAMILY (expected mp|off|omol|polar)" >&2; exit 2 ;;
esac

MODEL="${MODEL_SEL:-medium-mpa-0}"

export EXP2_MACE_FAMILY="$FAMILY"
export EXP2_MACE_MODEL="$MODEL"
export EXP2_ENABLE_CUEQ="${CUEQ:-1}"
[ -n "$HEAD" ] && export EXP2_MACE_HEAD="$HEAD"
export EXP2_DATA_DIR="${EXP2_DATA_DIR:-$EXP2_DATASETS_ROOT/li3po4}"
export EXP2_RESULTS_DIR="${EXP2_RESULTS_DIR:-$EXP_DIR/results_mace_li3po4}"
# li3po4_*.xyz carries momenta in amu*A/fs rather than ASE units; resample so
# Dynamis samples 300 K Maxwell-Boltzmann velocities instead of starting at ~2.9 K.
export EXP2_RESAMPLE_VELOCITIES="${EXP2_RESAMPLE_VELOCITIES:-1}"
export EXP2_DRY_RUN="${EXP2_DRY_RUN:-$DRY_RUN}"

if [ "$DRY_RUN" = "0" ]; then
    exp2_require_dataset "$DATASET" "$EXP2_DATA_DIR"
fi

CELLS_1N=()
CELLS_2N=()
CELLS_4N=()
CELLS_8N=()

add_1n() { CELLS_1N+=("$1"); }
add_2n() { CELLS_2N+=("$1"); }
add_4n() { CELLS_4N+=("$1"); }
add_8n() { CELLS_8N+=("$1"); }

M="$MODEL"
# --- Li3PO4 (Zenodo li3po4.zip: 32K -> 1.01M atoms), EXPERIMENT_PLAN.md 3.2 ---
if [ "$STUDY" = "all" ] || [ "$STUDY" = "weak" ]; then
    add_1n "${M}:li3po4_32032.xyz:1:weak:${EXCHANGER}:weak32k:${WU}:${TD}"
    add_1n "${M}:li3po4_60928.xyz:2:weak:${EXCHANGER}:weak32k:${WU}:${TD}"
    add_1n "${M}:li3po4_126720.xyz:4:weak:${EXCHANGER}:weak32k:${WU}:${TD}"
    add_2n "${M}:li3po4_256256.xyz:weak:${EXCHANGER}:weak32k:${WU}:${TD}"
    add_4n "${M}:li3po4_501760.xyz:weak:${EXCHANGER}:weak32k:${WU}:${TD}"
    add_8n "${M}:li3po4_1010240.xyz:weak:${EXCHANGER}:weak32k:${WU}:${TD}"
fi
# Compute-bound strong: plan says start at the smallest W_min in {1,2,4,8} that
# fits HBM. W=1/2/4/8 are enumerated anyway so the OOM boundary is recorded;
# for MACE-MP medium-mpa-0 (~1.8 MB/atom) only W=16 and W=32 actually run.
if [ "$STUDY" = "all" ] || [ "$STUDY" = "strong" ] || [ "$STUDY" = "strong1m" ]; then
    for W in 1 2 4; do add_1n "${M}:li3po4_1010240.xyz:${W}:strong:${EXCHANGER}:strong1m:${WU}:${TD}"; done
    add_2n "${M}:li3po4_1010240.xyz:strong:${EXCHANGER}:strong1m:${WU}:${TD}"
    add_4n "${M}:li3po4_1010240.xyz:strong:${EXCHANGER}:strong1m:${WU}:${TD}"
    add_8n "${M}:li3po4_1010240.xyz:strong:${EXCHANGER}:strong1m:${WU}:${TD}"
fi
if [ "$STUDY" = "all" ] || [ "$STUDY" = "strong" ] || [ "$STUDY" = "strong61k" ]; then
    for W in 1 2 4; do add_1n "${M}:li3po4_60928.xyz:${W}:strong:${EXCHANGER}:strong61k:${WU}:${TD}"; done
    add_2n "${M}:li3po4_60928.xyz:strong:${EXCHANGER}:strong61k:${WU}:${TD}"
    add_4n "${M}:li3po4_60928.xyz:strong:${EXCHANGER}:strong61k:${WU}:${TD}"
    add_8n "${M}:li3po4_60928.xyz:strong:${EXCHANGER}:strong61k:${WU}:${TD}"
fi

submit_batch() {
    local nodes="$1" jobname="$2" walltime="$3" script="$4"
    shift 4
    [ $# -eq 0 ] && return 0
    if [ -n "$NODES_ONLY" ] && [ "$NODES_ONLY" != "$nodes" ]; then
        return 0
    fi
    echo ">>> Submitting $jobname ($nodes nodes, $# cells, time=$walltime)"
    "$SCRIPT_DIR/sbatch_submit.sh" \
        --nodes="$nodes" --segment="$nodes" \
        --job-name="$jobname" --time="$walltime" \
        "$script" "$@"
}

JOB_PREFIX="mace-${DATASET}-${FAMILY}-${STUDY}"
submit_batch 1 "${JOB_PREFIX}-1n" "01:30:00" "$SCRIPT_DIR/run_mace_single_node.sbatch" "${CELLS_1N[@]}"
submit_batch 2 "${JOB_PREFIX}-2n" "01:00:00" "$SCRIPT_DIR/run_mace_multi_node.sbatch"  "${CELLS_2N[@]}"
submit_batch 4 "${JOB_PREFIX}-4n" "01:00:00" "$SCRIPT_DIR/run_mace_multi_node.sbatch"  "${CELLS_4N[@]}"
submit_batch 8 "${JOB_PREFIX}-8n" "01:00:00" "$SCRIPT_DIR/run_mace_multi_node.sbatch"  "${CELLS_8N[@]}"
