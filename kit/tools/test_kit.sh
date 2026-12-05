#!/bin/bash
# kit.sh update/status/contribute and install.sh: the kit/ios add-on goes only to projects that have it (or install --ios).
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)   # the kit/ folder under test
fails=0
checks=0
tmp=$(mktemp -d "${TMPDIR:-/tmp}/kit-sh-test.XXXXXX")
tmp=$(cd "$tmp" && pwd -P)
trap 'rm -rf "$tmp"' EXIT
ok() { checks=$((checks + 1)); }
fail() { checks=$((checks + 1)); echo "FAIL $1"; fails=$((fails + 1)); }
check() { if eval "$2"; then ok; else fail "$1"; fi; }
g() { git -c user.email=t@example.com -c user.name=t -c init.defaultBranch=main "$@"; }

# Fake dev-kit with tags v9.0.0 and v9.0.1 (v9.0.1 changes a tool and an ios file).
dk=$tmp/dev-kit
mkdir -p "$dk"; cp -R "$root" "$dk/kit"; find "$dk/kit" -name __pycache__ -prune -exec rm -rf {} +
mkdir -p "$dk/kit/ios"; echo one > "$dk/kit/ios/addon.txt"; echo v9.0.0 > "$dk/kit/VERSION"
printf '# Changelog\n\n## v9.0.1\n- two\n\n## v9.0.0\n- one\n' > "$dk/CHANGELOG.md"
g -C "$dk" init -q; g -C "$dk" add -A; g -C "$dk" commit -qm one; g -C "$dk" tag v9.0.0
echo two > "$dk/kit/ios/addon.txt"; echo "# two" >> "$dk/kit/tools/lane.sh"; echo v9.0.1 > "$dk/kit/VERSION"
g -C "$dk" commit -qam two; g -C "$dk" tag v9.0.1

# project <name> <with_ios>: a repo with kit/ at v9.0.0.
project() {
    local p=$tmp/$1; mkdir -p "$p"; g -C "$p" init -q
    mkdir -p "$tmp/x-$1"; g -C "$dk" archive v9.0.0 kit | tar -x -C "$tmp/x-$1"
    cp -R "$tmp/x-$1/kit" "$p/kit"; [ "$2" = 1 ] || rm -rf "$p/kit/ios"
    g -C "$p" add -A; g -C "$p" commit -qm init
}
kit() { (cd "$tmp/$1" && env -u KIT_ATTRIBUTION KIT_NO_ENV=1 GIT_AUTHOR_NAME=t GIT_AUTHOR_EMAIL=t@example.com GIT_COMMITTER_NAME=t GIT_COMMITTER_EMAIL=t@example.com KIT_REMOTE="$dk" kit/tools/kit.sh "${@:2}"); }

project plain 0
out=$(kit plain status)
check "no ios: status reports no local edits" '[[ $out == *"no local edits"* ]]'
kit plain update v9.0.1 > /dev/null
check "no ios: update applies" 'grep -q "# two" "$tmp/plain/kit/tools/lane.sh" && [ "$(cat "$tmp/plain/kit/VERSION")" = v9.0.1 ]'
check "no ios: update does not add kit/ios" '[ ! -e "$tmp/plain/kit/ios" ]'

project mobile 1
kit mobile update v9.0.1 > /dev/null
check "with ios: update refreshes kit/ios" '[ "$(cat "$tmp/mobile/kit/ios/addon.txt")" = two ]'

# ops add-on (v1.1.0): kept where it was, or where the old kit had the dashboard in kit/tools/; not added otherwise.
mkdir -p "$dk/kit/ops"; echo ops > "$dk/kit/ops/ops.txt"; echo v9.0.2 > "$dk/kit/VERSION"
g -C "$dk" add -A; g -C "$dk" commit -qm three; g -C "$dk" tag v9.0.2
project plainops 0; rm -rf "$tmp/plainops/kit/ops" "$tmp/plainops/kit/tools/test_qa_dashboard.py"; g -C "$tmp/plainops" commit -qam "no ops" || true
kit plainops update v9.0.2 > /dev/null
check "ops: not added to a plain project" '[ ! -e "$tmp/plainops/kit/ops" ]'
project oldops 0; rm -rf "$tmp/oldops/kit/ops"; touch "$tmp/oldops/kit/tools/test_qa_dashboard.py"; g -C "$tmp/oldops" add -A; g -C "$tmp/oldops" commit -qm old
kit oldops update v9.0.2 --force > /dev/null   # the fake old file is a local edit here
check "ops: kept for a kit that had the dashboard in kit/tools" '[ -f "$tmp/oldops/kit/ops/ops.txt" ]'
project iosops 1; rm -rf "$tmp/iosops/kit/ops"; g -C "$tmp/iosops" add -A; g -C "$tmp/iosops" commit -qm ios || true
kit iosops update v9.0.2 > /dev/null
check "ops: an iOS project that dropped kit/ops stays without it" '[ ! -e "$tmp/iosops/kit/ops" ]'
project noops 1; rm -rf "$tmp/noops/kit/ops"; g -C "$tmp/noops" add -A; g -C "$tmp/noops" commit -qm ios || true
kit noops update v9.0.2 --no-ops > /dev/null
check "ops: --no-ops leaves it out on update" '[ ! -e "$tmp/noops/kit/ops" ] && [ -d "$tmp/noops/kit/ios" ] && [ "$(cat "$tmp/noops/kit/VERSION")" = v9.0.2 ]'
kit oldops update --no-ops > /dev/null
check "ops: --no-ops on the same tag removes kit/ops" '[ ! -e "$tmp/oldops/kit/ops" ] && [ -d "$tmp/oldops/kit/tools" ]'

# contribute from a project without ios keeps dev-kit's kit/ios.
project edit 0
touch "$tmp/edit/CLAUDE.local.md"
echo "# local" >> "$tmp/edit/kit/tools/lane.sh"
g -C "$dk" config receive.denyCurrentBranch ignore
kit edit contribute fix-x > /dev/null
check "contribute: branch has the edit" 'g -C "$dk" show fix-x:kit/tools/lane.sh | grep -q "# local"'
check "contribute: branch keeps kit/ios" 'g -C "$dk" cat-file -e fix-x:kit/ios/addon.txt'
check "contribute: no co-author trailer by default" '! g -C "$dk" log -1 --format=%B fix-x | grep -qi co-authored-by:'

# install.sh (only inside dev-kit itself).
if [ -f "$root/../install.sh" ]; then
    src=$tmp/src; g clone -q "$dk" "$src"; g -C "$src" checkout -q v9.0.0
    cp "$root/../install.sh" "$src/"; mkdir -p "$src/templates/core" "$src/templates/ios"
    echo 'KIT_PROJECT="myproject"' > "$src/templates/core/kit.env.example"; echo '## iOS (kit/ios/)' > "$src/templates/ios/AGENTS.ios.md"; echo '# KIT_STUB=1' > "$src/templates/ios/kit.ios.env"
    echo '# template rules' > "$src/templates/core/AGENTS.md"
    mkdir -p "$tmp/i1" "$tmp/i2" "$tmp/i3"; g -C "$tmp/i1" init -q; g -C "$tmp/i2" init -q; g -C "$tmp/i3" init -q
    "$src/install.sh" "$tmp/i1" > /dev/null
    check "install: no kit/ios without --ios" '[ -d "$tmp/i1/kit/tools" ] && [ ! -e "$tmp/i1/kit/ios" ]'
    check "install: AGENTS.md from template" 'grep -q "template rules" "$tmp/i1/AGENTS.md"'
    check "install: CLAUDE.md links to AGENTS.md, no GEMINI.md" '[ "$(readlink "$tmp/i1/CLAUDE.md")" = AGENTS.md ] && [ ! -e "$tmp/i1/GEMINI.md" ] && [ ! -L "$tmp/i1/GEMINI.md" ]'
    check "agent_rules --check: passes after install" '"$tmp/i1/kit/tools/agent_rules.sh" --check "$tmp/i1" > /dev/null'
    "$src/install.sh" "$tmp/i2" --ios > /dev/null
    check "install --ios: has kit/ios" '[ -f "$tmp/i2/kit/ios/addon.txt" ]'
    check "install --ios: iOS section in AGENTS.md, seen through CLAUDE.md" 'grep -q "^## iOS (kit/ios/)" "$tmp/i2/CLAUDE.md"'
    check "install --ios: kit.ios.env scaffolded" 'grep -q KIT_STUB "$tmp/i2/kit.ios.env"'
    check "install: no kit.ios.env without --ios" '[ ! -e "$tmp/i1/kit.ios.env" ]'
    mkdir -p "$tmp/i5"; g -C "$tmp/i5" init -q; echo 'KIT_MINE=1' > "$tmp/i5/kit.ios.env"
    "$src/install.sh" "$tmp/i5" --ios > /dev/null
    check "install --ios: existing kit.ios.env is kept" 'grep -q KIT_MINE "$tmp/i5/kit.ios.env" && ! grep -q KIT_STUB "$tmp/i5/kit.ios.env"'
    echo '# my rules' > "$tmp/i3/CLAUDE.md"; g -C "$tmp/i3" add CLAUDE.md; g -C "$tmp/i3" commit -qm rules
    "$src/install.sh" "$tmp/i3" > /dev/null
    check "install: existing CLAUDE.md moved to AGENTS.md, template not copied" 'grep -q "my rules" "$tmp/i3/AGENTS.md" && ! grep -q "template rules" "$tmp/i3/AGENTS.md"'
    check "install: existing repo gets the link" '[ "$(readlink "$tmp/i3/CLAUDE.md")" = AGENTS.md ]'
    check "install: no kit/ops without --ops" '[ ! -e "$tmp/i1/kit/ops" ]'
    mkdir -p "$src/kit/ops"; echo ops > "$src/kit/ops/ops.txt"; mkdir -p "$tmp/i4"; g -C "$tmp/i4" init -q
    "$src/install.sh" "$tmp/i4" --ops > /dev/null
    check "install --ops: has kit/ops, no kit/ios" '[ -f "$tmp/i4/kit/ops/ops.txt" ] && [ ! -e "$tmp/i4/kit/ios" ]'
fi

# agent_rules.sh on its own.
ar=$root/tools/agent_rules.sh
mkdir -p "$tmp/a1" "$tmp/a2"; g -C "$tmp/a1" init -q; g -C "$tmp/a2" init -q
echo '# rules' > "$tmp/a1/CLAUDE.md"
check "agent_rules --check: plain CLAUDE.md fails" '! "$ar" --check "$tmp/a1" > /dev/null'
check "agent_rules --check: changes nothing" '[ -f "$tmp/a1/CLAUDE.md" ] && [ ! -L "$tmp/a1/CLAUDE.md" ] && [ ! -e "$tmp/a1/AGENTS.md" ]'
"$ar" "$tmp/a1" > /dev/null
check "agent_rules: moves and links" 'grep -q "# rules" "$tmp/a1/AGENTS.md" && [ "$(readlink "$tmp/a1/CLAUDE.md")" = AGENTS.md ] && [ ! -e "$tmp/a1/GEMINI.md" ]'
check "agent_rules: second run is a no-op" '[ -z "$("$ar" "$tmp/a1")" ]'
echo '# a' > "$tmp/a2/AGENTS.md"; echo '# gemini only' > "$tmp/a2/GEMINI.md"
check "agent_rules: GEMINI.md next to AGENTS.md fails (Antigravity would load both)" '! "$ar" "$tmp/a2" > /dev/null'
check "agent_rules: never touches that file" 'grep -q "gemini only" "$tmp/a2/GEMINI.md" && [ "$(readlink "$tmp/a2/CLAUDE.md")" = AGENTS.md ]'
rm "$tmp/a2/GEMINI.md"; ln -s AGENTS.md "$tmp/a2/GEMINI.md"
check "agent_rules --check: GEMINI.md link also fails" '! "$ar" --check "$tmp/a2" > /dev/null'

if [ $fails -eq 0 ]; then echo "PASS $checks kit.sh checks"; else echo "FAIL $fails of $checks kit.sh checks"; exit 1; fi
