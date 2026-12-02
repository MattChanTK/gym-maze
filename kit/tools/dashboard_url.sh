#!/bin/bash
# Moved to kit/ops/dashboard_url.sh (ops add-on, v1.1.0). This stub runs it there. Removed in v1.2.0.
new="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/ops/dashboard_url.sh"
[ -x "$new" ] || { echo "dashboard_url.sh moved to kit/ops/ (ops add-on): kit/ops/ is missing here. Install it with dev-kit's ./install.sh --ops." >&2; exit 1; }
echo "note: kit/tools/dashboard_url.sh moved to kit/ops/dashboard_url.sh" >&2
exec "$new" "$@"
