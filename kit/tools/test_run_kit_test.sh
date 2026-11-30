#!/bin/bash
# Project KIT_* and other inherited env must not leak through run_kit_test.sh.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
fails=0
checks=0
ok() { checks=$((checks + 1)); }
fail() { checks=$((checks + 1)); echo "FAIL $1"; fails=$((fails + 1)); }

export KIT_MAC_PASS_CMD=tools/leaked-from-project.sh
export KIT_LINT_CHANGELOG_POINTER=NOT_A_POINTER.md
export KIT_APP_FILE_RE='^leaked/'
export KIT_MAIN_BRANCH=not-main
export GIT_DIR=/nonexistent/git-dir
export PYTHONPATH=/nonexistent/pypath

probe=$("$here/run_kit_test.sh" env) || { echo "FAIL run_kit_test.sh env exited $?"; exit 1; }

echo "$probe" | grep -qx "KIT_NO_ENV=1" && ok || fail "KIT_NO_ENV=1 was not set"
echo "$probe" | grep -q "^KIT_MAC_PASS_CMD=" && fail "KIT_MAC_PASS_CMD leaked" || ok
echo "$probe" | grep -q "^KIT_LINT_CHANGELOG_POINTER=" && fail "KIT_LINT_CHANGELOG_POINTER leaked" || ok
echo "$probe" | grep -q "^KIT_APP_FILE_RE=" && fail "KIT_APP_FILE_RE leaked" || ok
echo "$probe" | grep -q "^KIT_MAIN_BRANCH=" && fail "KIT_MAIN_BRANCH leaked" || ok
echo "$probe" | grep -q "^GIT_DIR=" && fail "GIT_DIR leaked" || ok
echo "$probe" | grep -q "^PYTHONPATH=" && fail "PYTHONPATH leaked" || ok
echo "$probe" | grep -q "^HOME=" && ok || fail "HOME missing"
echo "$probe" | grep -q "^PATH=" && ok || fail "PATH missing"
echo "$probe" | grep -q "^TMPDIR=" && ok || fail "TMPDIR missing"

# The leak that broke a project's swift_gate tests: a parent KIT_MAC_PASS_CMD
# must not change the default mac-pass name in the wait message.
sg="$here/../ios/test_swift_gate.sh"
if [ -x "$sg" ]; then
    out=$(mktemp "${TMPDIR:-/tmp}/kit-run-kit-test.XXXXXX")
    if "$here/run_kit_test.sh" "$sg" >"$out" 2>&1; then
        ok
    else
        fail "test_swift_gate.sh failed under a leaked KIT_MAC_PASS_CMD"
        tail -5 "$out"
    fi
    rm -f "$out"
fi

if [ "$fails" -eq 0 ]; then
    echo "PASS $checks run_kit_test checks"
else
    echo "FAIL $fails of $checks run_kit_test checks"
    exit 1
fi
