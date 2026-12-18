#!/bin/bash
set -euo pipefail
umask 077
repo="$(cd "$(dirname "$0")/.." && pwd)"
ws=${HEXA_WORKSPACE:-"$HOME/code"}
out="$(realpath -m "$2")"
cd "$ws/HexaShell-paired-v1"
export PYTHONPATH="$repo:$repo/tests:$ws/HexaShell-counterexamples/.venvs/mj:$ws/RUA-v2.14/bench/gaph_physics:$PWD"
export CUDA_VISIBLE_DEVICES="" MUJOCO_GL=disable OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cmd=("$ws/HexaShell/.venvs/research/bin/python" -Bu "$repo/bench/query_decisions.py" "$1" "$out")
if [[ $1 == live* ]]; then exec "$ws/qwen-vpn/with-campus-qwen" "${cmd[@]}"; fi
exec "${cmd[@]}"
