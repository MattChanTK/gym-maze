#!/bin/bash
# Which commands check.sh runs, from an optional lanes.conf at the repo root (not inside kit/).
#   kit/tools/ci_lanes.sh plan          lane names, one per line, or "default" when there is no config
#   kit/tools/ci_lanes.sh run           run those commands from the repo root (default: print and exit 0)
#   kit/tools/ci_lanes.sh run <lane>    run that one lane's command
# No lanes.conf: default. check.sh then runs every KIT_CHECKS line, as before.
# The smoke lane always runs when it is defined. A changed file that matches no glob runs every lane.
# Push to the main branch, a tag (refs/tags/*), or workflow_dispatch runs every lane.
# Diff: CI_LANES_BASE...CI_LANES_HEAD (PR base sha, or the previous tip on a push).
# With neither set: merge-base with origin/$KIT_MAIN_BRANCH against the working tree, plus untracked files.
# No origin ref: every lane. Renames count both paths (--no-renames).
# CI_LANES_FILES (tests): newline-separated paths, skips git. Globs are bash patterns; * matches '/'.
# path <glob> ignore   the file is matched and adds no lane. First matching path line wins.
# Bash 3.2 (macOS) and BSD tools. No jq, no yq.
set -euo pipefail

lane_names=()
lane_cmds=()
path_globs=()
path_lanes=()
files=()
selected=""
force_all=0
CFG=""

usage() { echo "usage: ci_lanes.sh plan|run" >&2; exit 2; }

event_name() { printf '%s' "${CI_LANES_EVENT:-${GITHUB_EVENT_NAME:-}}"; }
ref_name() { printf '%s' "${CI_LANES_REF:-${GITHUB_REF:-}}"; }

is_zero_sha() {
    case "$1" in
        0000000000000000000000000000000000000000) return 0 ;;
        *) return 1 ;;
    esac
}

valid_lane_name() {
    case "$1" in
        ''|ignore|default|all) return 1 ;;
    esac
    case "$1" in
        *[!A-Za-z0-9_-]*) return 1 ;;
    esac
    case "$1" in
        [A-Za-z]*) return 0 ;;
        *) return 1 ;;
    esac
}

valid_glob() {
    [ -n "$1" ] || return 1
    case "$1" in
        *[[:space:]]*|*'$'*|*'`'*) return 1 ;;
        *'"'*|*"'"*|*'|'*|*';'*|*'&'*|*'('*|*')'*|*'\'*|*'<'*|*'>'*|*'#'*) return 1 ;;
    esac
    return 0
}

lane_known() {
    local name
    for name in "${lane_names[@]+"${lane_names[@]}"}"; do
        if [ "$name" = "$1" ]; then return 0; fi
    done
    return 1
}

command_for() {
    local want=$1 i=0 name
    for name in "${lane_names[@]+"${lane_names[@]}"}"; do
        if [ "$name" = "$want" ]; then
            printf '%s\n' "${lane_cmds[$i]}"
            return 0
        fi
        i=$((i + 1))
    done
    return 1
}

config_path() {
    local p root
    if [ -n "${CI_LANES_CONFIG:-}" ]; then
        p=$CI_LANES_CONFIG
    elif [ -n "${KIT_LANES_FILE:-}" ]; then
        p=$KIT_LANES_FILE
    else
        root=$(git rev-parse --show-toplevel 2>/dev/null || pwd)
        p=$root/lanes.conf
    fi
    case "$p" in
        /*) printf '%s\n' "$p" ;;
        *) printf '%s\n' "$(pwd)/$p" ;;
    esac
}

trim_left() {
    local s=$1
    while [ "${s# }" != "$s" ]; do s=${s# }; done
    while [ "${s#$'\t'}" != "$s" ]; do s=${s#$'\t'}; done
    printf '%s' "$s"
}

load_config() {
    local line key rest name cmd glob lane i n
    lane_names=()
    lane_cmds=()
    path_globs=()
    path_lanes=()
    [ -f "$CFG" ] || return 2
    while IFS= read -r line || [ -n "$line" ]; do
        line=${line%$'\r'}
        line=$(trim_left "$line")
        case "$line" in
            ''|'#'*) continue ;;
        esac
        key=${line%% *}
        if [ "$key" = "$line" ]; then rest=""; else rest=${line#* }; fi
        case "$key" in
            lane)
                case "$rest" in
                    *" "*) name=${rest%% *}; cmd=${rest#* } ;;
                    *) echo "ci_lanes: lane '$rest' needs a command ($CFG)" >&2; return 1 ;;
                esac
                if ! valid_lane_name "$name"; then
                    echo "ci_lanes: bad lane name '$name' ($CFG)" >&2
                    return 1
                fi
                if lane_known "$name"; then
                    echo "ci_lanes: duplicate lane '$name' ($CFG)" >&2
                    return 1
                fi
                lane_names+=("$name")
                lane_cmds+=("$cmd")
                ;;
            path)
                case "$rest" in
                    *" "*) glob=${rest%% *}; lane=${rest#* } ;;
                    *) echo "ci_lanes: path '$rest' needs a lane ($CFG)" >&2; return 1 ;;
                esac
                case "$lane" in
                    *" "*) echo "ci_lanes: path lane '$lane' must be one word ($CFG)" >&2; return 1 ;;
                esac
                if ! valid_glob "$glob"; then
                    echo "ci_lanes: bad glob '$glob' ($CFG)" >&2
                    return 1
                fi
                if [ "$lane" != ignore ] && ! valid_lane_name "$lane"; then
                    echo "ci_lanes: bad lane name '$lane' ($CFG)" >&2
                    return 1
                fi
                path_globs+=("$glob")
                path_lanes+=("$lane")
                ;;
            *)
                echo "ci_lanes: bad line in $CFG: $line" >&2
                return 1
                ;;
        esac
    done <"$CFG"
    if [ "${#lane_names[@]}" -eq 0 ]; then
        echo "ci_lanes: $CFG defines no lanes" >&2
        return 1
    fi
    i=0
    n=${#path_lanes[@]}
    while [ "$i" -lt "$n" ]; do
        lane=${path_lanes[$i]}
        if [ "$lane" != ignore ] && ! lane_known "$lane"; then
            echo "ci_lanes: unknown lane '$lane' for path '${path_globs[$i]}' ($CFG)" >&2
            return 1
        fi
        i=$((i + 1))
    done
    return 0
}

has_selected() {
    case "$selected" in
        *"|$1|"*) return 0 ;;
        *) return 1 ;;
    esac
}

add_selected() {
    if has_selected "$1"; then return 0; fi
    selected="${selected}|$1|"
}

select_all() {
    local name
    selected=""
    for name in "${lane_names[@]+"${lane_names[@]}"}"; do
        add_selected "$name"
    done
}

match_glob() {
    local file=$1 glob=$2 ok=1 ext=0
    if shopt -q extglob; then ext=1; fi
    shopt -u extglob
    set -f
    case "$file" in
        $glob) ok=0 ;;
    esac
    set +f
    if [ "$ext" -eq 1 ]; then shopt -s extglob; fi
    return "$ok"
}

file_lane() {
    local file=$1 i=0 n glob lane
    n=${#path_globs[@]}
    while [ "$i" -lt "$n" ]; do
        glob=${path_globs[$i]}
        lane=${path_lanes[$i]}
        if match_glob "$file" "$glob"; then
            printf '%s\n' "$lane"
            return 0
        fi
        i=$((i + 1))
    done
    printf '%s\n' unmatched
}

classify() {
    local f lane
    if [ "$force_all" = 1 ]; then return 0; fi
    if lane_known smoke; then add_selected smoke; fi
    if [ "${#files[@]}" -eq 0 ]; then
        if ! lane_known smoke; then select_all; fi
        return 0
    fi
    for f in "${files[@]+"${files[@]}"}"; do
        lane=$(file_lane "$f")
        if [ "$lane" = unmatched ]; then
            select_all
            return 0
        fi
        if [ "$lane" != ignore ]; then add_selected "$lane"; fi
    done
}

runs_all() {
    local event ref main
    if [ "${CI_LANES_ALL:-}" = 1 ]; then return 0; fi
    event=$(event_name)
    ref=$(ref_name)
    case "$event" in
        workflow_dispatch) return 0 ;;
    esac
    case "$ref" in
        refs/tags/*) return 0 ;;
    esac
    main=${KIT_MAIN_BRANCH:-main}
    if [ "$event" = push ] && [ "$ref" = "refs/heads/$main" ]; then return 0; fi
    return 1
}

git_names() {
    local base head_rev main ref mb
    base=${CI_LANES_BASE:-}
    head_rev=${CI_LANES_HEAD:-HEAD}
    case "$base" in -*) echo "ci_lanes: bad base" >&2; return 1 ;; esac
    case "$head_rev" in -*) echo "ci_lanes: bad head" >&2; return 1 ;; esac
    if [ -n "$base" ]; then
        git --no-pager diff -z --name-only --no-renames "${base}...${head_rev}"
        return
    fi
    # Same base as kit_selftest.sh. Every commit on the branch counts, not only HEAD~1.
    main=${KIT_MAIN_BRANCH:-main}
    ref="origin/$main"
    if ! git rev-parse --verify -q "$ref" >/dev/null; then
        echo "ci_lanes: no $ref; running all lanes" >&2
        return 2
    fi
    mb=$(git merge-base HEAD "$ref") || {
        echo "ci_lanes: no merge-base with $ref; running all lanes" >&2
        return 2
    }
    git --no-pager diff -z --name-only --no-renames "$mb" || return 1
    git ls-files -z --others --exclude-standard
}

load_changed() {
    local line event base tmp st
    files=()
    force_all=0
    if [ -n "${CI_LANES_FILES+x}" ]; then
        while IFS= read -r line; do
            if [ -n "$line" ]; then files+=("$line"); fi
        done <<< "${CI_LANES_FILES}"
        return 0
    fi
    event=$(event_name)
    base=${CI_LANES_BASE:-}
    if [ "$event" = pull_request ] && { [ -z "$base" ] || is_zero_sha "$base"; }; then
        echo "ci_lanes: no PR base; running all lanes" >&2
        select_all
        force_all=1
        return 0
    fi
    if [ -n "$base" ] && is_zero_sha "$base"; then
        echo "ci_lanes: empty base; running all lanes" >&2
        select_all
        force_all=1
        return 0
    fi
    tmp=$(mktemp "${TMPDIR:-/tmp}/ci-lanes.XXXXXX")
    git_names >"$tmp" && st=0 || st=$?
    if [ "$st" -eq 2 ]; then
        rm -f "$tmp"
        select_all
        force_all=1
        return 0
    fi
    if [ "$st" -ne 0 ]; then
        rm -f "$tmp"
        return 1
    fi
    while IFS= read -r -d '' line; do
        if [ -n "$line" ]; then files+=("$line"); fi
    done <"$tmp"
    rm -f "$tmp"
    return 0
}

decide() {
    selected=""
    force_all=0
    if runs_all; then
        select_all
        return 0
    fi
    load_changed || return 1
    classify
}

print_selected() {
    local name
    for name in "${lane_names[@]+"${lane_names[@]}"}"; do
        if has_selected "$name"; then printf '%s\n' "$name"; fi
    done
}

run_one() {
    local name=$1 cmd
    if ! command_for "$name" >/dev/null; then
        echo "ci_lanes: no command for $name" >&2
        return 1
    fi
    cmd=$(command_for "$name") || return 1
    printf 'ci_lanes: %s\n' "$name"
    bash -c "$cmd"
}

run_selected() {
    local name cmd st=0
    for name in "${lane_names[@]+"${lane_names[@]}"}"; do
        if ! has_selected "$name"; then continue; fi
        cmd=$(command_for "$name") || { echo "ci_lanes: no command for $name" >&2; return 1; }
        printf 'ci_lanes: %s\n' "$name"
        bash -c "$cmd" || st=1
    done
    return "$st"
}

main() {
    local cmd loaded root only
    cmd=${1:-run}
    only=${2:-}
    case "$cmd" in
        plan|run) ;;
        -h|--help) usage ;;
        *) usage ;;
    esac
    CFG=$(config_path)
    root=$(git rev-parse --show-toplevel 2>/dev/null || true)
    if [ -n "$root" ]; then cd "$root"; fi
    load_config && loaded=0 || loaded=$?
    if [ "$loaded" -eq 2 ]; then
        if [ "$cmd" = plan ]; then echo default; else echo "ci_lanes: default"; fi
        exit 0
    fi
    if [ "$loaded" -ne 0 ]; then exit 1; fi
    if [ "$cmd" = run ] && [ -n "$only" ]; then
        run_one "$only"
        return
    fi
    decide || exit 1
    if [ "$cmd" = plan ]; then
        print_selected
    else
        run_selected
    fi
}

main "$@"
