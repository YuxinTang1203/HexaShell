# Copy to config/env.sh. Run scripts/run_research.sh from the HexaShell directory.
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export ROBODOJO_ROOT="$root/.bench-data/RoboDojo"
export POLICY_ENV="$root/.venvs/research"
export EVAL_ENV=RoboDojo
export HEXASHELL_SAM3_URL="${HEXASHELL_SAM3_URL:-http://127.0.0.1:18300}"
# Configure HEXASHELL_API_BASE, HEXASHELL_MODEL and OPENAI_API_KEY in the calling shell.
# The default key file is ~/.config/hexashell/api-key and takes precedence if present.
# For the optional Qwen preset, set HEXASHELL_QWEN_NO_THINKING=1,
# HEXASHELL_REASONING_EFFORT="" and HEXASHELL_STREAM=0.
# Optionally select a specific simulation GPU with RESEARCH_SIM_GPU_UUID.
