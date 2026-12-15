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
export HEXASHELL_MAX_TURNS="${HEXASHELL_MAX_TURNS:-32}"
export HEXASHELL_RESEARCH_MAX_REQUESTS="${HEXASHELL_RESEARCH_MAX_REQUESTS:-32}"
export HEXASHELL_BUDGET_S="${HEXASHELL_BUDGET_S:-480}"
export HEXASHELL_REQUEST_TIMEOUT_S="${HEXASHELL_REQUEST_TIMEOUT_S:-90}"
export HEXASHELL_MAX_TOKENS="${HEXASHELL_MAX_TOKENS:-2400}"
exec bash scripts/run_one.sh "$@"
