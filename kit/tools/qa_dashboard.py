#!/usr/bin/env python3
"""Moved to kit/ops/qa_dashboard.py (ops add-on, v1.1.0). This stub runs it there, so an installed LaunchAgent keeps
working until you re-run `python3 kit/ops/qa_dashboard.py --install-launchagent`. Removed in v1.2.0."""
import os
import sys
if __name__ != "__main__":
    raise ImportError("qa_dashboard moved to kit/ops/qa_dashboard.py")
new = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ops", "qa_dashboard.py")
if not os.path.exists(new):
    sys.exit("qa_dashboard.py moved to kit/ops/ (ops add-on): kit/ops/ is missing here. Install it with dev-kit's ./install.sh --ops.")
sys.stderr.write("note: kit/tools/qa_dashboard.py moved to kit/ops/qa_dashboard.py\n")
os.execv(sys.executable, [sys.executable, new] + sys.argv[1:])
