#!/bin/bash
# Renamed and moved to kit/ops/setup_mac_runner.sh (ops add-on, v1.1.0). This stub runs it there. Removed in v1.2.0.
# The push guard (check-here) is core: kit/tools/runner_guard.sh.
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ "${1:-}" = check-here ] && exec "$here/runner_guard.sh"
new="$(dirname "$here")/ops/setup_mac_runner.sh"
[ -x "$new" ] || { echo "mac_runner.sh is now kit/ops/setup_mac_runner.sh (ops add-on): kit/ops/ is missing here. Install it with dev-kit's ./install.sh --ops." >&2; exit 1; }
echo "note: kit/tools/mac_runner.sh is now kit/ops/setup_mac_runner.sh" >&2
exec "$new" "$@"
