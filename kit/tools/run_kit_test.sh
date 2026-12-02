#!/bin/bash
# Run a kit self-test in a clean environment: no project kit.env, no inherited KIT_*,
# and no stray GIT_* / PYTHONPATH from the caller.
#   kit/tools/run_kit_test.sh command [args…]
# kit/tools/check.sh uses this for every kit self-test. Apps that also run those
# tests (for example from tools/test_py.sh) should call this script the same way.
# Do not source lib.sh here: that would load kit.env and copy ignored files.
set -euo pipefail
[ $# -ge 1 ] || { echo "usage: kit/tools/run_kit_test.sh command [args…]"; exit 2; }

clean_path="/usr/bin:/bin:/usr/sbin:/sbin"
for d in /usr/local/bin /opt/homebrew/bin "${HOME:-}/.local/bin"; do
    [ -n "$d" ] && [ -d "$d" ] && clean_path="$clean_path:$d"
done

env_args=(
    PATH="$clean_path"
    HOME="${HOME:-/tmp}"
    TMPDIR="${TMPDIR:-/tmp}"
    LANG="${LANG:-C}"
    KIT_NO_ENV=1
    KIT_QA_LOG_DIR="${TMPDIR:-/tmp}/kit-test-logs"   # lane.sh logs from tests stay out of ~/qa-logs
)
[ -n "${USER:-}" ] && env_args+=("USER=$USER")
[ -n "${LOGNAME:-}" ] && env_args+=("LOGNAME=$LOGNAME")
[ -n "${LC_ALL:-}" ] && env_args+=("LC_ALL=$LC_ALL")

exec env -i "${env_args[@]+"${env_args[@]}"}" "$@"
