#!/bin/bash
# Every fast test, one line per suite plus failures.
# No suites.conf: KIT_CHECKS in kit.env, one command per line, as before.
# suites.conf at the repo root: the suites ci_suites.sh picks for this diff (always + owners).
# Always: changelog size, agent rules file, lint_repo.py workflows (Mac CI steps in a lane).
# Runs the kit's own tool tests (via run_kit_test.sh, a clean env) only when kit/ changed (kit_selftest.sh;
# KIT_SELFTEST=1 forces them). Exits 1 if any suite fails.
set -o pipefail
source "$(dirname "$0")/lib.sh"
refuse_protected_checkout || exit 1
failed=()
run() {
    local label="$1"; shift
    bash -c "$*" 2>&1 | sed "s/^/$label/" || failed+=("${label%%:*}: $*")
}
# Kit self-tests: no project kit.env, no inherited KIT_*.
kit_test() { run "Kit:    " "$KIT_DIR/tools/run_kit_test.sh" "$@"; }
[ -f docs/CHANGELOG.md ] && run "Kit:    " python3 $KIT_DIR/tools/roll_changelog.py --check
# One copy of the agent rules (AGENTS.md; CLAUDE.md a link to it; no GEMINI.md).
{ [ -e AGENTS.md ] || [ -e CLAUDE.md ]; } && run "Kit:    " "$KIT_DIR/tools/agent_rules.sh" --check .
# Every Mac step of this repo's own CI goes through a lane (no-op without .github/workflows).
run "Kit:    " python3 $KIT_DIR/tools/lint_repo.py workflows
selftest=$("$KIT_DIR/tools/kit_selftest.sh")
if [ "${selftest%% *}" != skip ]; then   # unsure = run
    kit_test python3 -I $KIT_DIR/tools/test_kit_env.py
    kit_test python3 -I $KIT_DIR/tools/test_scan_secrets.py
    kit_test python3 -I $KIT_DIR/tools/test_scrub_report.py
    kit_test python3 -I $KIT_DIR/tools/test_roll_changelog.py
    kit_test $KIT_DIR/tools/test_worktree.sh
    kit_test $KIT_DIR/tools/test_lane.sh
    kit_test $KIT_DIR/tools/test_ci_suites.sh
    kit_test $KIT_DIR/tools/test_qa.sh
    kit_test $KIT_DIR/tools/test_kit.sh
    kit_test $KIT_DIR/tools/test_commit.sh
    kit_test $KIT_DIR/tools/test_runner_guard.sh
    kit_test $KIT_DIR/tools/test_ci_runner.sh
    kit_test python3 -I $KIT_DIR/tools/test_lane_shared.py
    kit_test $KIT_DIR/tools/test_protect_main.sh
    kit_test python3 -I $KIT_DIR/tools/test_lint_repo.py
    kit_test python3 -I $KIT_DIR/tools/test_layout_rules.py
    kit_test $KIT_DIR/tools/test_run_kit_test.sh
    kit_test $KIT_DIR/tools/test_protected_checkout.sh
    kit_test $KIT_DIR/tools/test_kit_selftest.sh
    if [ -d "$KIT_DIR/ops" ]; then
        kit_test python3 -I $KIT_DIR/ops/test_qa_dashboard.py
        kit_test $KIT_DIR/ops/test_setup_mac_runner.sh
    fi
    if [ -d "$KIT_DIR/ios" ]; then
        for t in "$KIT_DIR"/ios/test_*.py; do kit_test python3 -I "$t"; done
        kit_test $KIT_DIR/ios/test_swift_gate.sh
        kit_test $KIT_DIR/ios/test_select_xcode.sh
        kit_test $KIT_DIR/ios/test_mac_pass.sh
        kit_test $KIT_DIR/ios/test_check_layouts.sh
        kit_test $KIT_DIR/ios/test_testflight_guard.sh
    fi
else
    echo "Kit:    self-tests ${selftest}"
fi
# No suites.conf: every KIT_CHECKS line. With one: ci_suites.sh picks the suites for this diff.
suite_plan=$("$KIT_DIR/tools/ci_suites.sh" plan) || { echo "CHECK FAILED: ci_suites"; exit 1; }
if [ "$suite_plan" = default ]; then
    while IFS= read -r cmd; do
        [ -n "${cmd// }" ] && run "Repo:   " "$cmd"
    done <<< "${KIT_CHECKS:-}"
else
    while IFS= read -r suite; do
        [ -n "$suite" ] && run "Repo:   " "$KIT_DIR/tools/ci_suites.sh run $suite"
    done <<< "$suite_plan"
fi
if [ ${#failed[@]} -gt 0 ]; then
    printf 'CHECK FAILED: %s\n' "${failed[@]+"${failed[@]}"}"
    exit 1
fi
echo "CHECK PASS"
