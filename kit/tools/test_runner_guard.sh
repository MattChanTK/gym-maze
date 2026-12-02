#!/bin/bash
# runner_guard.sh (push.sh's guard) with a fake gh and fake runner files: no network.
set -euo pipefail
tool="$(cd "$(dirname "$0")" && pwd)/runner_guard.sh"
fails=0
checks=0
tmp=$(mktemp -d "${TMPDIR:-/tmp}/kit-runner-guard-test.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
ok() { checks=$((checks + 1)); }
fail() { checks=$((checks + 1)); echo "FAIL $1"; fails=$((fails + 1)); }
check() { if eval "$2"; then ok; else fail "$1"; fi; }
key() { echo "${1//\//_}"; }
mkdir -p "$tmp/vis" "$tmp/runners"
cat > "$tmp/gh" <<'GH'
#!/bin/bash
f="$FAKE/vis/$(echo "${2#repos/}" | tr / _)"; [ -f "$f" ] || exit 1; cat "$f"
GH
chmod +x "$tmp/gh"
vis() { echo "$2" > "$tmp/vis/$(key "$1")"; }
runner() { mkdir -p "$tmp/runners/${1#*/}"; printf '\xef\xbb\xbf{"gitHubUrl": "https://github.com/%s"}' "$1" > "$tmp/runners/${1#*/}/.runner"; }
here() { # origin-url
    rm -rf "$tmp/repo"; git init -q "$tmp/repo"; git -C "$tmp/repo" remote add origin "$1"
    (cd "$tmp/repo" && env FAKE="$tmp" KIT_GH="$tmp/gh" KIT_RUNNERS_DIR="$tmp/runners" "$tool")
}
out=$tmp/out
vis o/pub public; runner o/pub
vis o/priv private; runner o/priv
runner o/gone
check "public repo with runner fails (https)" '! here https://github.com/o/pub.git > "$out" 2>&1 && grep -q UNSAFE "$out"'
check "public repo with runner fails (ssh)" '! here git@github.com:o/pub.git > /dev/null 2>&1'
check "fix names the ops tool" 'grep -q "kit/ops/setup_mac_runner.sh remove o/pub" "$out"'
check "private repo with runner passes" 'here https://github.com/o/priv > /dev/null 2>&1'
check "repo without runner passes quietly" '[ -z "$(here https://github.com/o/other 2>&1)" ]'
check "unknown visibility warns, passes" 'here https://github.com/o/gone > "$out" 2>&1 && grep -q warning "$out"'
if [ "$fails" -gt 0 ]; then echo "FAIL $fails of $checks runner guard checks"; exit 1; fi
echo "PASS $checks runner guard checks"
