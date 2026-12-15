#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
py=.venvs/research/bin/python
out=results/gaph_physics
mkdir -p "$out"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export OPENAI_API_KEY=offline-test HEXASHELL_API_KEY_FILE=""
"$py" -c 'import mujoco; assert mujoco.__version__=="3.3.7"'
cp bench/gaph_physics/*.py "$out/"
for phase in study transverse dual adaptive verify view; do
    "$py" "$out/$phase.py" | tee "$out/$phase.log"
done
