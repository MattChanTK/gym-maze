#!/bin/bash
# Hold a heavy (1), light (N, default 3) or quick (Q, default 10; 30 s cap) run-queue slot, then run the command.
#   tools/lane.sh heavy|light|quick [--] command [args…]
# The slot is a kernel lock on an open file, so it frees when this process
# exits, crashes, or is kill -9'd. No pid files. See docs/TESTING.md.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
exec python3 "$here/lane.py" "$@"
