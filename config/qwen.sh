# Qwen3.8-Flash. Source after loading the model/endpoint in the machine env.
# The archived PyRUA run had no HTTP cap beyond the decision and time limits.
case "${HEXASHELL_QWEN_PROFILE:-history}" in
    history)
        export HEXASHELL_QWEN_NO_THINKING="${HEXASHELL_QWEN_NO_THINKING:-0}"
        export HEXASHELL_REASONING_EFFORT="${HEXASHELL_REASONING_EFFORT-high}"
        export HEXASHELL_MAX_TOKENS="${HEXASHELL_MAX_TOKENS:-8192}"
        export HEXASHELL_REQUEST_TIMEOUT_S="${HEXASHELL_REQUEST_TIMEOUT_S:-900}"
        export HEXASHELL_NUDGES="${HEXASHELL_NUDGES:-20}"
        ;;
    smoke)
        export HEXASHELL_QWEN_NO_THINKING=1 HEXASHELL_REASONING_EFFORT=""
        export HEXASHELL_MAX_TOKENS="${HEXASHELL_MAX_TOKENS:-2400}"
        export HEXASHELL_REQUEST_TIMEOUT_S="${HEXASHELL_REQUEST_TIMEOUT_S:-90}"
        ;;
    *) echo 'HEXASHELL_QWEN_PROFILE must be history or smoke' >&2; return 2 ;;
esac
export HEXASHELL_STREAM="${HEXASHELL_STREAM:-0}"

# Share defaults with bench.adaptive_suite without sourcing executable machine settings there.
_qwen_budget() {
    local preset turns seconds paired ablation
    while read -r preset turns seconds paired ablation; do
        [[ "$preset" == "${HEXASHELL_QWEN_PROFILE:-history}" ]] || continue
        export HEXASHELL_MAX_TURNS="${HEXASHELL_MAX_TURNS:-$turns}"
        export HEXASHELL_BUDGET_S="${HEXASHELL_BUDGET_S:-$seconds}"
        export HEXASHELL_PAIRED_REQUEST_LIMIT="${HEXASHELL_PAIRED_REQUEST_LIMIT:-$paired}"
        return 0
    done < "$(dirname "${BASH_SOURCE[0]}")/research_budgets.conf"
    echo 'Missing Qwen budget preset' >&2
    return 2
}
_qwen_budget || return 2
unset -f _qwen_budget
