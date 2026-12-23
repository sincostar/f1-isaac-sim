#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
isaac_root="${ISAAC_SIM_ROOT:-${repo_root}/../isaacsim-6.0.1}"
if [[ ! -x "${isaac_root}/python.sh" ]]; then
    printf 'Set ISAAC_SIM_ROOT to an Isaac Sim installation with python.sh.\n' >&2
    exit 1
fi
cd -- "$repo_root"
exec env -u LD_LIBRARY_PATH -u LD_PRELOAD -u PYTHONPATH -u PYTHONHOME \
    -u PYTHONEXE -u CONDA_PREFIX "${isaac_root}/python.sh" -m cap.service "$@"
