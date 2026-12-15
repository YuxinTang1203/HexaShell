#!/usr/bin/env bash
# Same upstream client and simulator as run_one.sh. Keep the native manual and expose only optional Fast and AGP for GAPH.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -lt 4 || $# -gt 6 ]]; then
    echo "usage: bash scripts/run_research.sh TASK SEED LAYOUTS GPU [EVAL_NUM] [NAME]" >&2
    exit 2
fi
export HEXASHELL_RESEARCH="${HEXASHELL_RESEARCH:-minimal_native}"
export HEXASHELL_MOTION="${HEXASHELL_MOTION:-v2}"
exec bash scripts/run_one.sh "$@"
