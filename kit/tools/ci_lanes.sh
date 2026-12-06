#!/bin/bash
# v1.4.0 name for ci_suites.sh. Kept for one release so existing workflows keep working; removed in v1.8.0.
exec "$(cd "$(dirname "$0")" && pwd)/ci_suites.sh" "$@"
