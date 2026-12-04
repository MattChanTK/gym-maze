#!/bin/bash
# commit.sh: no Co-authored-by trailer unless KIT_ATTRIBUTION is set (environment or kit.env).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
fails=0
checks=0
tmp=$(mktemp -d "${TMPDIR:-/tmp}/kit-commit-test.XXXXXX")
tmp=$(cd "$tmp" && pwd -P)
trap 'rm -rf "$tmp"' EXIT
ok() { checks=$((checks + 1)); }
fail() { checks=$((checks + 1)); echo "FAIL $1"; fails=$((fails + 1)); }
check() { if eval "$2"; then ok; else fail "$1"; fi; }

repo=$tmp/repo
mkdir -p "$repo/kit/tools"
cp "$here/commit.sh" "$here/lib.sh" "$here/scan_secrets.py" "$here/kit_env.py" "$repo/kit/tools/"
git -C "$repo" init -q
git -C "$repo" config user.email t@example.com
git -C "$repo" config user.name t
touch "$repo/CLAUDE.local.md"
echo init > "$repo/init.txt"
git -C "$repo" add init.txt
git -C "$repo" commit -qm init

# Drop the clean-env KIT_NO_ENV only when a case must read kit.env. Never inherit KIT_ATTRIBUTION.
run() {
    env -u KIT_ATTRIBUTION GIT_AUTHOR_NAME=t GIT_AUTHOR_EMAIL=t@example.com \
        GIT_COMMITTER_NAME=t GIT_COMMITTER_EMAIL=t@example.com "$@"
}

body() { git -C "$repo" log -1 --format=%B; }

compact() { printf '%s' "$1" | tr -d '[:space:]'; }

echo one > "$repo/one.txt"
run "$repo/kit/tools/commit.sh" "one" one.txt >/dev/null
b=$(body)
check "default commit has no co-author trailer" '! grep -qi "co-authored-by:" <<< "$b"'
check "default body is the subject only" '[ "$(compact "$b")" = one ]'

echo body > "$repo/body.txt"
run "$repo/kit/tools/commit.sh" $'sub\n\nbody text' body.txt >/dev/null
b=$(body)
check "message body kept and no trailer" 'grep -qx "body text" <<< "$b" && ! grep -qi "co-authored-by:" <<< "$b"'

echo blank > "$repo/blank.txt"
run env KIT_ATTRIBUTION="" "$repo/kit/tools/commit.sh" "blank" blank.txt >/dev/null
b=$(body)
check "empty KIT_ATTRIBUTION adds no trailer" '[ "$(compact "$b")" = blank ]'

echo spaces > "$repo/spaces.txt"
run env KIT_ATTRIBUTION="   " "$repo/kit/tools/commit.sh" "spaces" spaces.txt >/dev/null
b=$(body)
check "blank KIT_ATTRIBUTION adds no trailer" '[ "$(compact "$b")" = spaces ]'

echo env > "$repo/env.txt"
run env KIT_ATTRIBUTION="Co-authored-by: Env Person <env@example.com>" \
    "$repo/kit/tools/commit.sh" "env opt-in" env.txt >/dev/null
b=$(body)
check "KIT_ATTRIBUTION adds the co-author trailer" 'grep -qx "Co-authored-by: Env Person <env@example.com>" <<< "$b"'

printf '%s\n' 'KIT_ATTRIBUTION="Co-authored-by: Kit Env <kit@example.com>"' > "$repo/kit.env"
echo kitenv > "$repo/kitenv.txt"
run env -u KIT_NO_ENV "$repo/kit/tools/commit.sh" "kit.env opt-in" kitenv.txt >/dev/null
b=$(body)
check "kit.env KIT_ATTRIBUTION adds the co-author trailer" 'grep -qx "Co-authored-by: Kit Env <kit@example.com>" <<< "$b"'

printf '%s\n' 'KIT_ATTRIBUTION=""' > "$repo/kit.env"
echo emptyenv > "$repo/emptyenv.txt"
run env -u KIT_NO_ENV "$repo/kit/tools/commit.sh" "empty kit.env" emptyenv.txt >/dev/null
b=$(body)
check "empty kit.env KIT_ATTRIBUTION adds no trailer" '[ "$(compact "$b")" = emptykit.env ]'

printf '%s\n' 'KIT_ATTRIBUTION="   "' > "$repo/kit.env"
echo wsenv > "$repo/wsenv.txt"
run env -u KIT_NO_ENV "$repo/kit/tools/commit.sh" "ws kit.env" wsenv.txt >/dev/null
b=$(body)
check "blank kit.env KIT_ATTRIBUTION adds no trailer" '[ "$(compact "$b")" = wskit.env ]'

if [ $fails -eq 0 ]; then echo "PASS $checks commit.sh checks"; else echo "FAIL $fails of $checks commit.sh checks"; exit 1; fi
