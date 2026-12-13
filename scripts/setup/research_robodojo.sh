#!/usr/bin/env bash
# Prepare an isolated simulator client. Leave the supplied checkout and its layouts untouched.
set -euo pipefail
cd "$(dirname "$0")/../.."
source_root="$(realpath "${1:?supply the existing RoboDojo checkout}")"
target="${2:-$PWD/.bench-data/RoboDojo}"
if [[ -e "$target" || -L "$target" ]]; then
    echo "Use a fresh output path. Already exists: $target" >&2
    exit 2
fi
for path in env src scripts env_cfg task utils XPolicyLab pyproject.toml Assets third_party; do
    [[ -e "$source_root/$path" ]] || { echo "Missing $source_root/$path" >&2; exit 2; }
done
mkdir -p "$(dirname "$target")"
mkdir "$target"
target="$(realpath "$target")"
cp -a "$source_root"/{env,src,scripts,env_cfg,task,utils,XPolicyLab,pyproject.toml} "$target/"
for path in Assets third_party; do
    ln -s "$(realpath "$source_root/$path")" "$target/$path"
done
adapter="$target/XPolicyLab/policy/HexaShell"
if [[ -L "$adapter" ]]; then unlink "$adapter"; fi
ln -sT "$PWD/xpolicylab/HexaShell" "$adapter"
if ! grep -q ROBODOJO_LAYOUT_IDS "$target/env/seed_manager/seed_manager.py"; then
    patch -d "$target" -p1 --batch < scripts/patches/robodojo-layout-ids.patch
fi
# One RoboDojo environment per policy server. Respect device UUID selection
# for hosts where Isaac and CUDA enumerate the physical GPUs differently.
sed -Ei 's/^([[:space:]]+)num_envs: *[0-9]+/\1num_envs: 1/' "$target/env_cfg/sim/sim_config.yml"
grep -qE '^[[:space:]]*num_envs: *1$' "$target/env_cfg/sim/sim_config.yml"
sed -i 's/export CUDA_VISIBLE_DEVICES="${device_id}"/export CUDA_VISIBLE_DEVICES="${RESEARCH_SIM_GPU_UUID:-${device_id}}"/' "$target/scripts/eval_policy.sh"
echo "ROBODOJO_ROOT=$target"
