#!/bin/bash
# The vendored dev-kit in this repo: kit/ at a pinned tag (kit/VERSION). Projects upgrade when they choose.
#   kit/tools/kit.sh status                 pinned version, latest tag, local edits to kit/
#   kit/tools/kit.sh update [tag] [--force] [--no-ops]
#                                           replace kit/ with that tag (default: latest). Refuses if kit/ has local edits
#                                           (--force drops them). --no-ops leaves out the ops add-on (kit/ops/).
#   kit/tools/kit.sh contribute <branch>    put this repo's kit/ edits on a dev-kit branch and push it (ask first), then open a PR there
# Remote: KIT_REMOTE in kit.env (default github.com/MattChanTK/dev-kit). Never commits in this repo: commit kit/ yourself.
set -euo pipefail
source "$(dirname "$0")/lib.sh"
remote=${KIT_REMOTE:-https://github.com/MattChanTK/dev-kit.git}
pinned=$(cat "$KIT_DIR/VERSION" 2>/dev/null || echo none)
tmp=$(mktemp -d "${TMPDIR:-/tmp}/kit.XXXXXX"); trap 'rm -rf "$tmp"' EXIT

latest_tag() { git ls-remote --tags --refs "$remote" 'v*' | sed 's|.*refs/tags/||' | sort -V | tail -1; }
fetch_tag() { git clone -q --depth 1 --branch "$1" "$remote" "$tmp/dk" 2>/dev/null || { echo "Can't fetch $1 from $remote"; exit 1; }; }
# copy_kit <from> <to>: replace folder <to> with <from>, without __pycache__. Add-ons only where <to> had them:
# kit/ios/; kit/ops/ (also added for kits from before v1.1.0, whose dashboard was in kit/tools/). --no-ops: never kit/ops/.
copy_kit() {
    local had_ios=0 had_ops=0; [ -d "$2/ios" ] && had_ios=1
    if [ -d "$2/ops" ] || [ -f "$2/tools/test_qa_dashboard.py" ]; then had_ops=1; fi
    rm -rf "$2"; cp -R "$1" "$2"; find "$2" -name __pycache__ -prune -exec rm -rf {} +
    [ $had_ios -eq 1 ] || rm -rf "$2/ios"
    [ $had_ops -eq 1 ] && [ "${no_ops:-0}" = 0 ] || rm -rf "$2/ops"
}
# local_edits: files in kit/ that differ from the pinned tag (needs the tag fetched into $tmp/dk).
# A project without kit/ios/ or kit/ops/ (add-on not installed) is not a local edit.
local_edits() {
    local ex=(--exclude=__pycache__ --exclude=VERSION); [ -d "$KIT_DIR/ios" ] || ex+=(--exclude=ios); [ -d "$KIT_DIR/ops" ] || ex+=(--exclude=ops)
    diff -rq "${ex[@]+"${ex[@]}"}" "$tmp/dk/kit" "$KIT_DIR" | sed "s|$tmp/dk/||; s|$(pwd)/||" || true
}

case "${1:-status}" in
status)
    echo "kit $pinned (latest $(latest_tag))"
    fetch_tag "$pinned"; edits=$(local_edits)
    [ -z "$edits" ] && echo "no local edits" || { echo "local edits (send with kit.sh contribute):"; echo "$edits"; }
    ;;
update)
    tag=; force=0; no_ops=0
    for a in "${@:2}"; do
        case "$a" in --force) force=1 ;; --no-ops) no_ops=1 ;; -*) echo "unknown option $a"; exit 2 ;; *) tag=$a ;; esac
    done
    [ -n "$tag" ] || tag=$(latest_tag)
    if [ "$tag" = "$pinned" ]; then
        if [ $no_ops = 1 ] && [ -d "$KIT_DIR/ops" ]; then rm -rf "$KIT_DIR/ops"; echo "removed kit/ops/ (ops add-on). Run kit/tools/check.sh, then commit kit/."; exit 0; fi
        echo "already on $tag"; exit 0
    fi
    fetch_tag "$pinned"; edits=$(local_edits)
    if [ -n "$edits" ] && [ $force = 0 ]; then
        echo "kit/ has local edits; contribute them first (kit.sh contribute <branch>) or pass --force to drop them:"; echo "$edits"; exit 1
    fi
    rm -rf "$tmp/dk"; fetch_tag "$tag"
    copy_kit "$tmp/dk/kit" "$KIT_DIR"; echo "$tag" > "$KIT_DIR/VERSION"
    echo "kit $pinned -> $tag. What changed:"
    sed -n "/^## $tag/,/^## $pinned/p" "$tmp/dk/CHANGELOG.md" | sed '$d'
    echo "Run kit/tools/check.sh, then commit kit/."
    ;;
contribute)
    branch=${2:?usage: kit.sh contribute <branch>}
    fetch_tag "$pinned"; edits=$(local_edits)
    [ -n "$edits" ] || { echo "no local edits to contribute"; exit 0; }
    keep=$(cat "$tmp/dk/kit/VERSION")
    for a in ios ops; do   # project without an add-on: keep dev-kit's copy
        [ -d "$KIT_DIR/$a" ] || [ ! -d "$tmp/dk/kit/$a" ] || mv "$tmp/dk/kit/$a" "$tmp/$a"
    done
    copy_kit "$KIT_DIR" "$tmp/dk/kit"; echo "$keep" > "$tmp/dk/kit/VERSION"
    for a in ios ops; do [ ! -d "$tmp/$a" ] || mv "$tmp/$a" "$tmp/dk/kit/$a"; done
    git -C "$tmp/dk" checkout -q -b "$branch"
    git -C "$tmp/dk" add -A kit
    # Scan with this repo's secret values (dev-kit git-ignores these files).
    for f in CLAUDE.local.md ${KIT_SECRET_ENV_FILES:-.env.local}; do f=${f%,}; [ -f "$f" ] && cp "$f" "$tmp/dk/"; done
    (cd "$tmp/dk" && python3 kit/tools/scan_secrets.py) || { echo "Not pushed: secret found"; exit 1; }
    msg="From $(basename "$(pwd)") on $pinned: kit edits"
    if [ -n "$(printf '%s' "$ATTRIBUTION" | tr -d '[:space:]')" ]; then
        git -C "$tmp/dk" commit -q -m "$msg" -m "$ATTRIBUTION"
    else
        git -C "$tmp/dk" commit -q -m "$msg"
    fi
    git -C "$tmp/dk" push -q -u origin "$branch"
    echo "Pushed $branch to dev-kit (based on $pinned). Open a PR there; after merge and a new tag, run kit.sh update."
    ;;
*) sed -n '2,6p' "$0" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
