#!/bin/bash
# Push guard (core): refuse a push from a checkout whose repo has a self-hosted runner on this machine and is not private.
#   kit/tools/runner_guard.sh      exit 1 if this checkout's repo has a runner in KIT_RUNNERS_DIR and is not private
# push.sh runs it. kit/ops/setup_mac_runner.sh (ops add-on) sources it for the shared helpers. Never prints tokens.
gh=${KIT_GH:-gh}
runners_dir=${KIT_RUNNERS_DIR:-$HOME/actions-runners}

visibility() {      # repo -> private | public | internal | unknown
    local v
    v=$("$gh" api "repos/$1" --jq .visibility 2>/dev/null) || v=
    case "$v" in private|public|internal) echo "$v" ;; *) echo unknown ;; esac
}

repo_of_url() {     # GitHub URL -> owner/repo (last two path parts, no .git)
    local u=${1%/} rest
    u=${u%.git}
    u=${u//://}          # git@github.com:o/r -> git@github.com/o/r
    rest=${u%/*}
    echo "${rest##*/}/${u##*/}"
}

runner_repo() {     # runner dir -> owner/repo from its .runner file (empty if none)
    local url
    [ -f "$1/.runner" ] || return 0
    url=$(python3 -I -c 'import json,sys; print(json.load(open(sys.argv[1], encoding="utf-8-sig")).get("gitHubUrl", ""))' \
        "$1/.runner" 2>/dev/null) || return 0
    [ -n "$url" ] && repo_of_url "$url"
    return 0
}

runner_dir() { echo "$runners_dir/${1#*/}"; }

unsafe_line() { echo "UNSAFE  $1 is $2 but has a runner in $3: kit/ops/setup_mac_runner.sh remove $1"; }

check_here() {
    local url repo dir vis
    url=$(git remote get-url origin 2>/dev/null) || return 0
    repo=$(repo_of_url "$url")
    dir=$(runner_dir "$repo")
    [ "$(runner_repo "$dir")" = "$repo" ] || return 0
    vis=$(visibility "$repo")
    case "$vis" in
        private) return 0 ;;
        unknown) echo "runner guard: warning: could not check whether $repo is private (it has a runner in $dir)." >&2; return 0 ;;
        *) unsafe_line "$repo" "$vis" "$dir" >&2; return 1 ;;
    esac
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
    set -uo pipefail
    check_here
fi
