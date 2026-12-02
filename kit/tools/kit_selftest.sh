#!/bin/bash
# Should check.sh run the kit's own self-tests? Prints "run <why>" or "skip <why>".
#   kit/tools/kit_selftest.sh
# Each tag is already tested by dev-kit's CI (Linux + macOS), so a project only re-runs them when its kit/ changes:
# a kit bump or kit edit on this branch (kit/ differs from the merge base with origin/KIT_MAIN_BRANCH), uncommitted
# or untracked files in kit/, or inside dev-kit itself. Unknown base (no origin ref, shallow clone): run.
# KIT_SELFTEST=1 always runs, KIT_SELFTEST=0 always skips.
set -uo pipefail
source "$(dirname "$0")/lib.sh"
case "${KIT_SELFTEST:-}" in
    1) echo "run KIT_SELFTEST=1"; exit 0 ;;
    0) echo "skip KIT_SELFTEST=0"; exit 0 ;;
esac
if [ -d templates/core ] && [ -f install.sh ]; then echo "run dev-kit itself"; exit 0; fi
kit_rel=${KIT_DIR#"$(pwd -P)"/}
[ "$kit_rel" != "$KIT_DIR" ] || kit_rel=${KIT_DIR#"$(pwd)"/}
main=${KIT_MAIN_BRANCH:-main}
base=$(git merge-base HEAD "origin/$main" 2>/dev/null) || { echo "run no origin/$main to compare with"; exit 0; }
if ! git diff --quiet "$base" -- "$kit_rel" 2>/dev/null; then echo "run $kit_rel/ changed since origin/$main"; exit 0; fi
if [ -n "$(git ls-files --others --exclude-standard -- "$kit_rel" 2>/dev/null)" ]; then echo "run untracked files in $kit_rel/"; exit 0; fi
echo "skip $kit_rel/ unchanged since origin/$main ($(cat "$KIT_DIR/VERSION" 2>/dev/null), tested by dev-kit CI; KIT_SELFTEST=1 runs them)"
