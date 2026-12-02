#!/bin/bash
# One copy of the agent rules: AGENTS.md holds them. Antigravity, Codex, Cursor and others read AGENTS.md directly;
# CLAUDE.md is a symlink to it for Claude Code; Gemini CLI reads it via .gemini/settings.json (context.fileName).
# No GEMINI.md: Antigravity loads AGENTS.md and GEMINI.md both (rules stack), so a copy or link would load them twice.
#   kit/tools/agent_rules.sh [repo]          set up (moves an existing CLAUDE.md to AGENTS.md, adds the link)
#   kit/tools/agent_rules.sh --check [repo]  report only; exit 1 if not set up
# Never deletes rules: a real CLAUDE.md or a GEMINI.md next to AGENTS.md is left alone with a note.
# Stages nothing beyond the rename (git mv when tracked). Commit the result yourself.
set -euo pipefail
check=0; [ "${1:-}" = --check ] && { check=1; shift; }
dir=${1:-$(git rev-parse --show-toplevel)}
cd "$dir"
bad=0
if [ ! -e AGENTS.md ] && [ -f CLAUDE.md ] && [ ! -L CLAUDE.md ]; then
    if [ $check -eq 1 ]; then echo "CLAUDE.md holds the rules; run kit/tools/agent_rules.sh to move them to AGENTS.md"; exit 1; fi
    if git ls-files --error-unmatch CLAUDE.md >/dev/null 2>&1; then git mv CLAUDE.md AGENTS.md; else mv CLAUDE.md AGENTS.md; fi
    echo "moved CLAUDE.md to AGENTS.md"
fi
[ -e AGENTS.md ] || { echo "no AGENTS.md here"; [ $check -eq 1 ] && exit 1; exit 0; }
if [ -L CLAUDE.md ] && [ "$(readlink CLAUDE.md)" = AGENTS.md ]; then :
elif [ -e CLAUDE.md ] || [ -L CLAUDE.md ]; then
    echo "CLAUDE.md is not a link to AGENTS.md: merge anything it adds into AGENTS.md, delete it, run this again"; bad=1
elif [ $check -eq 1 ]; then echo "CLAUDE.md missing"; bad=1
else ln -s AGENTS.md CLAUDE.md; echo "linked CLAUDE.md -> AGENTS.md"
fi
if [ -e GEMINI.md ] || [ -L GEMINI.md ]; then
    echo "GEMINI.md found: Antigravity reads it on top of AGENTS.md. Merge anything it adds into AGENTS.md, delete it (Gemini CLI reads AGENTS.md via .gemini/settings.json)"; bad=1
fi
exit $bad
