#!/bin/bash
# mac_runner.sh with a fake gh and fake runner files: no network, no launchd, no real runner.
set -euo pipefail
tool="$(cd "$(dirname "$0")" && pwd)/mac_runner.sh"
fails=0
checks=0
tmp=$(mktemp -d "${TMPDIR:-/tmp}/kit-mac-runner-test.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
ok() { checks=$((checks + 1)); }
fail() { checks=$((checks + 1)); echo "FAIL $1"; fails=$((fails + 1)); }
check() { if eval "$2"; then ok; else fail "$1"; fi; }
key() { echo "${1//\//_}"; }
TOKEN=FAKE-TOKEN-0123456789

# Fake gh. Visibility in $tmp/vis/<owner_repo> (no file = API error). Variables in $tmp/vars/<owner_repo>.
mkdir -p "$tmp/vis" "$tmp/vars" "$tmp/home" "$tmp/runners"
cat > "$tmp/gh" <<'GH'
#!/bin/bash
key() { echo "${1//\//_}"; }
case "$1 $2" in
    "api -X") echo "$FAKE_TOKEN" ;;
    "variable set") echo "$7" > "$FAKE/vars/$(key "$5")" ;;
    "variable delete") rm -f "$FAKE/vars/$(key "$5")" ;;
    api\ repos/*) f="$FAKE/vis/$(key "${2#repos/}")"; [ -f "$f" ] || exit 1; cat "$f" ;;
    *) echo "fake gh: unexpected $*" >&2; exit 1 ;;
esac
GH
chmod +x "$tmp/gh"

# Fake runner tarball: config.sh writes .runner (or logs remove), svc.sh logs.
mkdir -p "$tmp/pkg"
cat > "$tmp/pkg/config.sh" <<'SH'
#!/bin/bash
if [ "$1" = remove ]; then echo remove >> calls; rm -f .runner; exit 0; fi
while [ $# -gt 0 ]; do [ "$1" = --url ] && url=$2; shift; done
printf '{"gitHubUrl": "%s"}' "$url" > .runner
SH
printf '#!/bin/bash\necho "svc $1" >> calls\n' > "$tmp/pkg/svc.sh"
chmod +x "$tmp/pkg/"*.sh
mkdir -p "$tmp/home/actions-runner"
tar -czf "$tmp/home/actions-runner/actions-runner-osx-arm64-9.9.9.tar.gz" -C "$tmp/pkg" config.sh svc.sh

run() { env HOME="$tmp/home" FAKE="$tmp" FAKE_TOKEN="$TOKEN" KIT_GH="$tmp/gh" KIT_RUNNERS_DIR="$tmp/runners" "$tool" "$@"; }
vis() { echo "$2" > "$tmp/vis/$(key "$1")"; }
runner() { # repo: existing runner dir for repo, with fake scripts
    local d="$tmp/runners/${1#*/}"; mkdir -p "$d"; cp "$tmp/pkg/"*.sh "$d/"
    printf '\xef\xbb\xbf{"gitHubUrl": "https://github.com/%s"}' "$1" > "$d/.runner"   # BOM, like the real file
}
out=$tmp/out

# register
vis o/pub public
check "register: public repo refused" '! run register o/pub > "$out" 2>&1'
check "register: refusal says not private" 'grep -q "not private" "$out"'
check "register: public repo gets no dir" '[ ! -e "$tmp/runners/pub" ]'
check "register: public repo gets no variable" '[ ! -e "$tmp/vars/o_pub" ]'
check "register: unknown visibility refused" '! run register o/nope > /dev/null 2>&1'
vis o/priv private
check "register: private repo works" 'run register o/priv > "$out" 2>&1'
check "register: runner configured for the repo" 'grep -q "github.com/o/priv" "$tmp/runners/priv/.runner"'
check "register: service installed and started" 'grep -q "svc install" "$tmp/runners/priv/calls" && grep -q "svc start" "$tmp/runners/priv/calls"'
check "register: variable set to default label" '[ "$(cat "$tmp/vars/o_priv")" = mac ]'
check "register: second time refused" '! run register o/priv > /dev/null 2>&1'
rm -f "$tmp/vars/o_priv"

# enable
check "enable: sets custom label" 'run enable o/priv m1 > /dev/null && [ "$(cat "$tmp/vars/o_priv")" = m1 ]'
vis o/priv2 private
check "enable: no runner dir refused" '! run enable o/priv2 > /dev/null 2>&1'
runner o/pub
check "enable: public repo refused" '! run enable o/pub > /dev/null 2>&1 && [ ! -e "$tmp/vars/o_pub" ]'

# audit
check "audit: public runner fails" '! run audit > "$out" 2>&1'
check "audit: lists private ok" 'grep -q "^ok .*o/priv" "$out"'
check "audit: lists public UNSAFE with fix" 'grep -q "^UNSAFE  o/pub is public.*remove o/pub" "$out"'

# check-here
here() { # origin-url
    rm -rf "$tmp/repo"; git init -q "$tmp/repo"; git -C "$tmp/repo" remote add origin "$1"
    (cd "$tmp/repo" && run check-here)
}
check "check-here: public repo with runner fails (https)" '! here https://github.com/o/pub.git > "$out" 2>&1 && grep -q UNSAFE "$out"'
check "check-here: public repo with runner fails (ssh)" '! here git@github.com:o/pub.git > /dev/null 2>&1'
check "check-here: private repo with runner passes" 'here https://github.com/o/priv > /dev/null 2>&1'
check "check-here: repo without runner passes quietly" '[ -z "$(here https://github.com/o/other 2>&1)" ]'
runner o/gone
check "check-here: unknown visibility warns, passes" 'here https://github.com/o/gone > "$out" 2>&1 && grep -q warning "$out"'

# remove
check "remove: wrong repo refused" '! run remove o/other > /dev/null 2>&1'
echo mac > "$tmp/vars/o_pub"
check "remove: public repo works" 'run remove o/pub > /dev/null 2>&1'
check "remove: unregistered" 'grep -q remove "$tmp/runners/pub/calls" && [ ! -e "$tmp/runners/pub/.runner" ]'
check "remove: variable cleared" '[ ! -e "$tmp/vars/o_pub" ]'
rm -rf "$tmp/runners/gone"
check "audit: all private passes" 'run audit > /dev/null 2>&1'
rm -rf "$tmp/runners"/*
check "audit: no runners passes" 'run audit 2>&1 | grep -q "No runners"'

# never prints the token
check "token never printed" '! grep -rq "$TOKEN" "$out"'
all=$( { run register o/pub; run enable o/priv; run remove o/priv; run audit; } 2>&1 || true)
check "token never printed (all commands)" '! grep -q "$TOKEN" <<< "$all"'

if [ "$fails" -gt 0 ]; then echo "FAIL $fails of $checks mac_runner.sh checks"; exit 1; fi
echo "PASS $checks mac_runner.sh checks"
