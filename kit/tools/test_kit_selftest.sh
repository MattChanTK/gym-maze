#!/bin/bash
# kit_selftest.sh: check.sh re-runs the kit's self-tests only when kit/ changed (or forced, or no base to compare with).
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)   # the kit/ folder under test
fails=0
checks=0
tmp=$(mktemp -d "${TMPDIR:-/tmp}/kit-selftest-test.XXXXXX")
tmp=$(cd "$tmp" && pwd -P)
trap 'rm -rf "$tmp"' EXIT
ok() { checks=$((checks + 1)); }
fail() { checks=$((checks + 1)); echo "FAIL $1"; fails=$((fails + 1)); }
check() { if eval "$2"; then ok; else fail "$1"; fi; }
g() { git -c user.email=t@example.com -c user.name=t -c init.defaultBranch=main "$@"; }

# A project with kit/ committed on main, pushed to a bare origin.
p=$tmp/app
mkdir -p "$p"; g -C "$p" init -q
cp -R "$root" "$p/kit"; find "$p/kit" -name __pycache__ -prune -exec rm -rf {} +
echo hi > "$p/app.txt"
g -C "$p" add -A; g -C "$p" commit -qm init
sel() { (cd "$p" && env KIT_NO_ENV=1 "$@" kit/tools/kit_selftest.sh); }

out=$(sel)
check "no origin: runs" '[[ $out == run* ]]'

g init -q --bare "$tmp/origin.git"; g -C "$p" remote add origin "$tmp/origin.git"; g -C "$p" push -q origin main 2>/dev/null
out=$(sel)
check "kit unchanged: skips" '[[ $out == skip* ]]'
out=$(sel KIT_SELFTEST=1)
check "KIT_SELFTEST=1: runs" '[[ $out == run* ]]'

echo more >> "$p/app.txt"; g -C "$p" commit -qam app
out=$(sel)
check "app-only change: skips" '[[ $out == skip* ]]'

echo "# edit" >> "$p/kit/tools/lane.sh"
out=$(sel)
check "uncommitted kit edit: runs" '[[ $out == run* ]]'
out=$(sel KIT_SELFTEST=0)
check "KIT_SELFTEST=0: skips" '[[ $out == skip* ]]'

g -C "$p" checkout -q -b bump; g -C "$p" commit -qam "kit bump"
out=$(sel)
check "kit change committed on a branch: runs" '[[ $out == run* ]]'

g -C "$p" checkout -q main; g -C "$p" checkout -q -- . 2>/dev/null || true
echo new > "$p/kit/tools/new_tool.sh"
out=$(sel)
check "untracked kit file: runs" '[[ $out == run* ]]'
rm "$p/kit/tools/new_tool.sh"

g -C "$p" checkout -q -b other; mkdir -p "$p/templates/core"; touch "$p/install.sh"
out=$(sel)
check "dev-kit itself: runs" '[[ $out == run* ]]'

[ $fails -eq 0 ] && echo "PASS $checks kit-selftest checks" || exit 1
