#!/bin/bash
# ci_runner.sh pick with a fake gh: no network.
set -uo pipefail
tool="$(cd "$(dirname "$0")" && pwd)/ci_runner.sh"
tmp=$(mktemp -d "${TMPDIR:-/tmp}/kit-ci-runner-test.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
fails=0
checks=0
TOKEN=FAKE-STATUS-TOKEN-0123456789
MAC='["self-hosted","macOS","mac"]'
HOSTED='"ubuntu-latest"'

# Fake gh: prints $tmp/runners (TSV the real --jq would make); exit 1 if $tmp/fail exists. Logs the token it saw.
cat > "$tmp/gh" <<'GH'
#!/bin/bash
echo "$GH_TOKEN" > "$FAKE/seen-token"
echo "$*" > "$FAKE/seen-args"
[ ! -e "$FAKE/fail" ] || exit 1
cat "$FAKE/runners"
GH
chmod +x "$tmp/gh"

pick() { # [VAR=value...]: run pick with private-repo defaults; prints stdout+stderr to $tmp/out
    rm -f "$tmp/output"
    env -i PATH="$PATH" FAKE="$tmp" KIT_GH="$tmp/gh" GITHUB_OUTPUT="$tmp/output" \
        KIT_MAC_RUNNER=mac CI_RUNNER_PRIVATE=true CI_RUNNER_REPO=o/app CI_RUNNER_HEAD_REPO= \
        CI_RUNNER_ON_GITHUB=false KIT_RUNNER_STATUS_TOKEN="$TOKEN" "$@" "$tool" pick > "$tmp/out" 2>&1
}
expect() { # name want
    checks=$((checks + 1))
    local got
    got=$(sed -n 's/^runs_on=//p' "$tmp/output" 2>/dev/null)
    if [ "$got" != "$2" ]; then echo "FAIL $1: got '$got' want '$2'"; sed 's/^/  /' "$tmp/out"; fails=$((fails + 1)); fi
}
no_token_printed() {
    checks=$((checks + 1))
    if grep -q "$TOKEN" "$tmp/out" "$tmp/output"; then echo "FAIL token printed"; fails=$((fails + 1)); fi
}

printf 'online\tself-hosted,macOS,ARM64,mac\n' > "$tmp/runners"
pick; expect "online runner" "$MAC"; no_token_printed
checks=$((checks + 1)); [ "$(cat "$tmp/seen-token")" = "$TOKEN" ] || { echo "FAIL token not passed to gh"; fails=$((fails + 1)); }
checks=$((checks + 1)); grep -q '^api repos/o/app/actions/runners' "$tmp/seen-args" || { echo "FAIL wrong API path"; fails=$((fails + 1)); }

printf 'offline\tself-hosted,macOS,mac\n' > "$tmp/runners"
pick; expect "offline runner" "$HOSTED"
printf 'offline\tself-hosted,macOS,mac\nonline\tself-hosted,macOS,mac\n' > "$tmp/runners"
pick; expect "one of two online" "$MAC"
printf 'online\tself-hosted,macOS,mac-old\n' > "$tmp/runners"
pick; expect "online runner, other label" "$HOSTED"
: > "$tmp/runners"
pick; expect "no runners" "$HOSTED"
touch "$tmp/fail"; printf 'online\tmac\n' > "$tmp/runners"
pick; expect "API error" "$HOSTED"; no_token_printed
rm -f "$tmp/fail"

printf 'online\tmac\n' > "$tmp/runners"
pick CI_RUNNER_PRIVATE=false; expect "public repo" "$HOSTED"
pick CI_RUNNER_PRIVATE=; expect "visibility unknown" "$HOSTED"
pick KIT_MAC_RUNNER=; expect "no variable" "$HOSTED"
pick CI_RUNNER_ON_GITHUB=true; expect "ci-on-github label" "$HOSTED"
pick CI_RUNNER_HEAD_REPO=stranger/app; expect "fork PR" "$HOSTED"
pick CI_RUNNER_HEAD_REPO=o/app; expect "same-repo PR" "$MAC"
pick 'KIT_MAC_RUNNER=mac","x'; expect "label with quotes" "$HOSTED"
pick CI_RUNNER_REPO=; expect "no repo" "$HOSTED"
pick KIT_RUNNER_STATUS_TOKEN=; expect "no token: GitHub-hosted (fail safe)" "$HOSTED"
checks=$((checks + 1)); grep -q '::warning::' "$tmp/out" || { echo "FAIL no warning without token"; fails=$((fails + 1)); }
# Public repo wins even with no token.
pick CI_RUNNER_PRIVATE=false KIT_RUNNER_STATUS_TOKEN=; expect "public, no token" "$HOSTED"

checks=$((checks + 1)); "$tool" >/dev/null 2>&1; [ $? -eq 2 ] || { echo "FAIL usage exit"; fails=$((fails + 1)); }

[ "$fails" -eq 0 ] && echo "PASS ci_runner.sh ($checks checks)" || echo "FAIL ci_runner.sh ($fails of $checks)"
[ "$fails" -eq 0 ]
