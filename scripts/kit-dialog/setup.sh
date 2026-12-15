# Source from RoboDojo launchers only. Keep the original Zenity for all other prompts.
if [[ ${HEXASHELL_KIT_AUTO_NO:-1} == 1 && -z ${HEXASHELL_REAL_ZENITY:-} ]]; then
    if real_zenity=$(type -P zenity); then
        export HEXASHELL_REAL_ZENITY="$real_zenity"
        export PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd):$PATH"
    fi
    unset real_zenity
fi
