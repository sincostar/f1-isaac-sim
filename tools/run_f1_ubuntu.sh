#!/usr/bin/env bash
# Launch F1 without inheriting another CUDA/Python environment.
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
isaac_root="${ISAAC_SIM_ROOT:-${repo_root}/../isaacsim-6.0.1}"
isaac_python="${isaac_root}/python.sh"

if [[ ! -x "$isaac_python" ]]; then
    printf 'Isaac Sim python.sh not found or not executable: %s\n' "$isaac_python" >&2
    printf 'Set ISAAC_SIM_ROOT to your Isaac Sim installation directory.\n' >&2
    exit 1
fi

cd -- "$repo_root"
# python.sh restores Isaac Sim's own library/module paths. In particular, an
# inherited CUDA 12.6 path can override the bundled CUDA 12.8 nvJitLink library.
exec env -u LD_LIBRARY_PATH -u LD_PRELOAD -u PYTHONPATH -u PYTHONHOME \
    -u PYTHONEXE -u CONDA_PREFIX \
    "$isaac_python" "$repo_root/run_cap.py" \
    --robot f1 --f1-policy standard --carton-physics fixed \
    --carton f5_rebound --attempts --policy "$repo_root/policies/f1.json" \
    --mode eval --episodes 1 --seed 7 --camera-hz 0 --no-ros-env "$@"
