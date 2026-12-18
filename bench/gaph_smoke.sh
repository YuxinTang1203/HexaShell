#!/bin/bash
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
ws=${HEXA_WORKSPACE:-"$HOME/code"}
cd "$ws/HexaShell-paired-v1"
export PYTHONPATH="$repo:$repo/tests:$ws/HexaShell-counterexamples/.venvs/mj:$ws/RUA-v2.14/bench/gaph_physics:$PWD"
export CUDA_VISIBLE_DEVICES="" MUJOCO_GL=disable OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec "$ws/HexaShell/.venvs/research/bin/python" -B "$repo/bench/gaph_smoke.py" "$@"
