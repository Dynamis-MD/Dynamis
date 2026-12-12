#!/usr/bin/env bash
# Build the Dynamis + MACE Python 3.12 venv on GB200 (aarch64, CUDA 13.0) and
# pre-warm MACE-MP checkpoints into ~/.cache/mace so compute nodes run offline.
#
# NOTE ON CUDA: Empire AI beta login nodes carry no system CUDA toolkit and no
# cuda module, so this script is normally run *inside* the NGC PyTorch container,
# where nvcc lives at /usr/local/cuda. Put this in cluster.local.env:
#     : "${EXP2_CUDA_HOME:=/usr/local/cuda}"
#     : "${EXP2_TORCH_CUDA_ARCH_LIST:=10.0}"   # GB200 = sm_100
#     : "${EXP2_VENV:=$HOME/mace-venv}"
# and submit with --container-image=nvcr.io/nvidia/pytorch:25.09-py3.
# uv is absent from that container, so EXP2_UV falls back to python -m venv + pip.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=/dev/null
source "$SCRIPT_DIR/_lib.sh"

exp2_export_cuda
export MACE_CACHE="${EXP2_MACE_CACHE:-$HOME/.cache/mace}"

# uv if available, otherwise stdlib venv + pip (NGC containers have no uv)
if command -v "$EXP2_UV" >/dev/null 2>&1; then
    USE_UV=1
else
    echo "NOTE: '$EXP2_UV' not on PATH — falling back to python -m venv + pip"
    USE_UV=0
fi
if [ ! -x "$CUDA_HOME/bin/nvcc" ]; then
    echo "ERROR: nvcc not found at $CUDA_HOME/bin/nvcc (set EXP2_CUDA_HOME in cluster.local.env)" >&2
    exit 1
fi

echo "=== setup_mace_env: Dynamis + MACE on GB200 ==="
echo "  REPO_ROOT : $REPO_ROOT"
echo "  VENV      : $VENV"
echo "  CUDA_HOME : $CUDA_HOME ($("$CUDA_HOME/bin/nvcc" --version | tail -n1))"
echo "  ARCH_LIST : $TORCH_CUDA_ARCH_LIST"

# 1. Create the venv
if [ ! -f "$VENV/bin/activate" ]; then
    if [ "$USE_UV" = "1" ]; then
        echo ">> Creating uv venv (Python $EXP2_PYTHON): $VENV"
        "$EXP2_UV" venv --python "$EXP2_PYTHON" "$VENV"
    else
        echo ">> Creating venv with $(python3 -V): $VENV"
        python3 -m venv "$VENV"
    fi
fi

# shellcheck source=/dev/null
source "$VENV/bin/activate"
pip_install() { if [ "$USE_UV" = "1" ]; then "$EXP2_UV" pip install "$@"; else pip install "$@"; fi; }
[ "$USE_UV" = "1" ] || pip install --upgrade pip

# 2. torch+cu130 FIRST — the C++/CUDA sub-packages link against this libtorch
if ! python -c "import torch,sys; sys.exit(0 if torch.__version__.split('+')[0]=='$EXP2_TORCH_VERSION' else 1)" 2>/dev/null; then
    echo ">> Installing torch==$EXP2_TORCH_VERSION from $EXP2_TORCH_INDEX"
    pip_install "torch==$EXP2_TORCH_VERSION" --index-url "$EXP2_TORCH_INDEX"
fi

# 3. Build + test tools
echo ">> Installing build/test dependencies"
pip_install cmake ninja scikit-build-core pybind11 pytest scipy

# 4. Expose Torch's CMake config. This MUST come after torch is installed:
#    `export X="$(...)"` does not trip `set -e`, so computing it earlier leaves
#    CMAKE_PREFIX_PATH silently empty and find_package(Torch) fails much later.
TORCH_CMAKE="$(python -c 'import torch,os; print(os.path.join(os.path.dirname(torch.__file__),"share","cmake"))')"
export CMAKE_PREFIX_PATH="$TORCH_CMAKE${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
test -n "$TORCH_CMAKE" || { echo "FATAL: could not locate torch share/cmake" >&2; exit 1; }

# 5. Pin torch so mace-torch / cuequivariance cannot pull a CPU or cu12x wheel over it
CONSTRAINT="$(mktemp)"
trap 'rm -f "$CONSTRAINT"' EXIT
python -c 'import torch; print(f"torch=={torch.__version__}")' > "$CONSTRAINT"
echo ">> Pinning $(cat "$CONSTRAINT")"

# 6. Editable Dynamis sub-packages.
# NOTE: dynamis_state MUST be installed before dynamis_integrator and
# dynamis_model because their CMakeLists locate installed dynamis_state headers.
echo ">> Installing Dynamis sub-packages + mace-cueq extra (editable, --no-build-isolation)"
rm -rf "$REPO_ROOT/dynamis_state/skbuild" "$REPO_ROOT/dynamis_model/skbuild" \
       "$REPO_ROOT/dynamis_integrator/build" "$REPO_ROOT/dynamis/skbuild"
(
    cd "$REPO_ROOT"
    pip_install --no-build-isolation --constraint "$CONSTRAINT" -e ./dynamis_state
    pip_install --no-build-isolation --constraint "$CONSTRAINT" \
        -e ./dynamis_integrator -e "./dynamis_model[mace-cueq]" -e ./dynamis
)

# 7. Pre-warm the MACE checkpoint so compute nodes need no internet
exp2_export_runtime
mkdir -p "$MACE_CACHE"
echo ">> Pre-warming MACE checkpoints into $MACE_CACHE"
python - "${EXP2_MACE_FAMILY:-mp}" "${EXP2_MACE_MODEL:-medium-mpa-0}" <<'PY'
import sys
from dynamis_model.nnp.mace import load_raw_mace_model
family, model = sys.argv[1], sys.argv[2]
print(f"  caching {family}/{model} ...", flush=True)
raw = load_raw_mace_model(model_family=family, model=model, device="cpu", enable_cueq=False)
r_max = float(getattr(raw, "r_max", float("nan")))
heads = list(getattr(raw, "heads", ["default"]))
print(f"    OK: r_max={r_max} heads={heads}")
PY

# 8. Verify imports
echo ">> Verifying Dynamis + MACE imports..."
python - <<'PY'
import torch
import dynamis, dynamis_state, dynamis_integrator, dynamis_model
from dynamis_model.nnp.mace import MACEModel, load_raw_mace_model
from dynamis_model.comm.exchanger import GPUDirectExchanger, PythonNCCLExchanger
import dynamis_state.dynamis_state_impl as _impl
assert hasattr(_impl, "radius_graph_pbc_select"), "missing radius_graph_pbc_select"
assert hasattr(_impl, "extract_halo_info"), "missing extract_halo_info"
try:
    import cuequivariance as cue
    cueq = cue.__version__
except ImportError:
    cueq = "MISSING"
print(f"torch={torch.__version__} cuda={torch.version.cuda} cueq={cueq} — ALL IMPORTS OK")
PY
echo "=== setup_mace_env complete ==="
