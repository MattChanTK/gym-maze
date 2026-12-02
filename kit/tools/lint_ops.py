#!/usr/bin/env python3
"""Renamed to kit/tools/lint_repo.py (v1.1.0: "ops" now names the ops add-on). This stub runs it, so KIT_CHECKS lines
that call lint_ops.py keep working. Removed in v1.2.0."""
import os
import sys
if __name__ != "__main__":
    raise ImportError("lint_ops was renamed to lint_repo")
new = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lint_repo.py")
sys.stderr.write("note: kit/tools/lint_ops.py is now kit/tools/lint_repo.py\n")
os.execv(sys.executable, [sys.executable, new] + sys.argv[1:])
