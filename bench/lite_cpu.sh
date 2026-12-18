#!/usr/bin/env bash
# CPU experiments use existing local fixtures. Only the 'live' command calls the model.
set -euo pipefail
umask 077
repo=$(cd "$(dirname "$0")/.." && pwd)
workspace=${HEXA_WORKSPACE:-"$HOME/code"}
python="$workspace/HexaShell/.venvs/research/bin/python"
export CUDA_VISIBLE_DEVICES="" MUJOCO_GL=disable OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$repo:$repo/tests:$workspace/HexaShell-counterexamples/.venvs/mj:$workspace/RUA-v2.14/bench/gaph_physics"
case "${1:-}" in
    world)
        cd "$workspace/RUA-CPU7"
        export PYTHONPATH="$PYTHONPATH:$PWD"
        exec "$python" -Bu "$repo/bench/world_audit.py"
        ;;
    effects)
        cd "$workspace/RUA-CPU7"
        export PYTHONPATH="$PYTHONPATH:$PWD"
        "$python" -Bu "$repo/bench/placement_capture.py" "$repo/results/probe" --probe
        exec "$python" -B "$repo/bench/effects_audit.py" "$repo/results"
        ;;
    continuity)
        cd "$workspace/RUA-CPU7"
        export PYTHONPATH="$PYTHONPATH:$PWD"
        "$python" -Bu "$repo/bench/placement_capture.py" "$repo/results/continuity" --evidence
        exec "$python" -B "$repo/bench/continuity_audit.py" "$repo/results/continuity"
        ;;
    placement)
        cd "$workspace/RUA-CPU7"
        export PYTHONPATH="$PYTHONPATH:$PWD"
        "$python" -B "$repo/bench/placement_capture.py" "$repo/results/placement"
        exec "$python" -B "$repo/bench/placement_audit.py" "$repo/results/placement"
        ;;
    live|dry|verify)
        cd "$workspace/HexaShell-paired-v1"
        export PYTHONPATH="$PYTHONPATH:$PWD"
        case "$1" in
            live) exec "$workspace/qwen-vpn/with-campus-qwen" "$python" -Bu "$repo/bench/recovery_pair.py" "$repo/results/paired-live" --live ;;
            dry) exec "$python" -Bu "$repo/bench/recovery_pair.py" "$repo/results/paired-dry" ;;
            verify) exec "$python" -Bu "$repo/bench/recovery_verify.py" "$repo/results/paired-live" ;;
        esac
        ;;
    *) echo "Usage: bash bench/lite_cpu.sh world|effects|continuity|placement|dry|live|verify" >&2; exit 2 ;;
esac
