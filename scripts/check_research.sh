#!/usr/bin/env bash
# Fully offline, including mock endpoints in the native upstream tests.
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin="${POLICY_PYTHON:-$PWD/.venvs/research/bin/python}"
if [[ ! -x "$python_bin" ]]; then python_bin=python3; fi
export OPENAI_API_KEY=offline-test PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
# Prevent machine presets from changing the offline comparison budgets or model.
for name in "${!HEXASHELL_@}"; do unset "$name"; done
export HEXASHELL_API_KEY_FILE=""
"$python_bin" -c "from hexashell.research.openvl import OpenVL; import pycocotools.mask"
"$python_bin" -B -m pytest -q tests/test_gaph*.py tests/test_adaptive*.py tests/test_research*.py tests/test_execution_gate*.py tests/test_pos*.py tests/test_qwen_settings.py tests/test_native_approach.py tests/test_shared_native_perception.py tests/test_{runtime,vision,sandbox,llm,compaction,motion,both,stops,cell_errors,clearance,carry}.py
