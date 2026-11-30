#!/bin/bash
# protect_main.sh with a fake gh: no network. Default is dry-run (writes nothing).
set -euo pipefail
tool="$(cd "$(dirname "$0")" && pwd)/protect_main.sh"
fails=0
checks=0
tmp=$(mktemp -d "${TMPDIR:-/tmp}/kit-protect-test.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
ok() { checks=$((checks + 1)); }
fail() { checks=$((checks + 1)); echo "FAIL $1"; fails=$((fails + 1)); }
check() { if eval "$2"; then ok; else fail "$1"; fi; }

mkdir -p "$tmp/calls" "$tmp/http"
# Fake gh. Status + body per request kind. Records method and body for POST/PUT.
cat > "$tmp/gh" <<'GH'
#!/bin/bash
store=$FAKE/http
log=$FAKE/calls
body=""
method=GET
path=""
while [ $# -gt 0 ]; do
    case "$1" in
        --include) shift ;;
        --method) method=$2; shift 2 ;;
        --input) body=$(cat "$2"); shift 2 ;;
        --jq) shift 2 ;;
        api) shift ;;
        -*) shift ;;
        *) path=${path:-$1}; shift ;;
    esac
done
id=
case "$path" in
    repos/*/rulesets/*)
        id=${path##*/}
        key=one
        ;;
    repos/*/rulesets)
        key=list
        ;;
    *)
        echo "fake gh: unexpected path $path" >&2
        exit 1
        ;;
esac
mkdir -p "$log"
echo "$method $path" >> "$log/trace"
if [ -n "$body" ]; then
    printf '%s\n' "$body" > "$log/${method}.json"
fi
status_file=$store/${key}.status
body_file=$store/${key}.body
status=200
[ -f "$status_file" ] && status=$(cat "$status_file")
[ -f "$body_file" ] || { echo "fake gh: no body for $key" >&2; exit 1; }
if [ "$method" = POST ]; then
    echo 42 > "$store/created.id"
fi
printf 'HTTP/2 %s\r\ncontent-type: application/json\r\n\r\n' "$status"
cat "$body_file"
[ "$status" -lt 400 ]
GH
chmod +x "$tmp/gh"

repo=$tmp/repo
git init -q "$repo"
git -C "$repo" remote add origin git@github.com:example/app.git

run() {
    env KIT_NO_ENV=1 KIT_GH="$tmp/gh" FAKE="$tmp" "$@"
}
# lib.sh cds to the kit tree, so tests always pass owner/repo (origin is not used).
inrepo() { run "$tool" example/app "$@"; }

# Empty list, dry-run
printf '[]\n' > "$tmp/http/list.body"
echo 200 > "$tmp/http/list.status"
out=$tmp/out
check "dry-run exits 0" 'inrepo > "$out"'
check "dry-run says nothing written" 'grep -q "nothing written" "$out"'
check "dry-run would create" 'grep -q "would create ruleset kit on example/app" "$out"'
check "dry-run requires tests" 'grep -q "\"context\": \"tests\"" "$out"'
check "dry-run requires swift ready" 'grep -q "\"context\": \"swift ready\"" "$out"'
check "dry-run blocks deletion" 'grep -q "\"type\": \"deletion\"" "$out"'
check "dry-run blocks force-push" 'grep -q "\"type\": \"non_fast_forward\"" "$out"'
check "dry-run has no bypass" 'grep -q "\"bypass_actors\": \[\]" "$out"'
check "dry-run did not POST or PUT" '! test -e "$tmp/calls/POST.json" && ! test -e "$tmp/calls/PUT.json"'

# --apply creates
check "apply creates" 'inrepo --apply > "$out"'
check "apply reports created" 'grep -q "Created ruleset kit on example/app" "$out"'
check "apply POSTed" 'test -f "$tmp/calls/POST.json"'
check "POST has no bypass" 'grep -q "\"bypass_actors\": \[\]" "$tmp/calls/POST.json"'
rm -f "$tmp/calls/POST.json" "$tmp/calls/PUT.json" "$tmp/calls/trace"

# Existing kit ruleset: union checks, keep stricter review count, keep extra rule
printf '[{"id": 7, "name": "kit"}]\n' > "$tmp/http/list.body"
cat > "$tmp/http/one.body" <<'JSON'
{
  "id": 7,
  "name": "kit",
  "enforcement": "active",
  "bypass_actors": [{"actor_id": 1, "actor_type": "User"}],
  "rules": [
    {"type": "deletion"},
    {"type": "required_status_checks", "parameters": {
      "strict_required_status_checks_policy": true,
      "required_status_checks": [{"context": "tests"}, {"context": "extra"}]
    }},
    {"type": "pull_request", "parameters": {
      "required_approving_review_count": 2,
      "dismiss_stale_reviews_on_push": true,
      "required_reviewers": [],
      "require_code_owner_review": false,
      "require_last_push_approval": false,
      "required_review_thread_resolution": false
    }},
    {"type": "max_file_size", "parameters": {"max_file_size": 10}}
  ]
}
JSON
echo 200 > "$tmp/http/one.status"
check "dry-run would update" 'inrepo > "$out" && grep -q "would update ruleset 7" "$out"'
check "unions extra check" 'grep -q "\"context\": \"extra\"" "$out"'
check "keeps tests and swift ready" 'grep -q "\"context\": \"tests\"" "$out" && grep -q "\"context\": \"swift ready\"" "$out"'
check "keeps stricter review count" 'grep -q "\"required_approving_review_count\": 2" "$out"'
check "keeps dismiss-stale true" 'grep -q "\"dismiss_stale_reviews_on_push\": true" "$out"'
check "keeps strict status policy" 'grep -q "\"strict_required_status_checks_policy\": true" "$out"'
check "keeps unknown rule type" 'grep -q "\"type\": \"max_file_size\"" "$out"'
check "strips bypass on the kit ruleset" 'grep -q "\"bypass_actors\": \[\]" "$out"'
check "apply updates existing" 'inrepo --apply > "$out" && grep -q "Updated ruleset kit (7)" "$out"'
check "apply PUTed" 'test -f "$tmp/calls/PUT.json" && ! test -f "$tmp/calls/POST.json"'
rm -f "$tmp/calls/POST.json" "$tmp/calls/PUT.json"

# 403
echo 403 > "$tmp/http/list.status"
printf '{"message":"Forbidden"}\n' > "$tmp/http/list.body"
check "403 exits 1" '! inrepo > "$out" 2>&1'
check "403 says plan does not enforce rulesets" 'grep -q "This plan does not enforce rulesets" "$out"'
echo 200 > "$tmp/http/list.status"
printf '[]\n' > "$tmp/http/list.body"

# KIT_REQUIRED_CHECKS override, explicit repo
check "custom checks" 'run "$tool" --apply example/other > "$out" && grep -q "Created ruleset kit on example/other" "$out"'
# reset default path used example/other via arg so origin was not needed
# Re-run dry-run with custom checks
check "KIT_REQUIRED_CHECKS" 'KIT_REQUIRED_CHECKS="lint,tests" run "$tool" example/app > "$out" && grep -q "\"context\": \"lint\"" "$out" && ! grep -q "swift ready" "$out"'

# A named non-kit ruleset is left alone (we only create kit)
printf '[{"id": 9, "name": "other"}]\n' > "$tmp/http/list.body"
rm -f "$tmp/calls/POST.json" "$tmp/calls/PUT.json"
check "ignores a differently named ruleset" 'inrepo --apply > "$out" && grep -q "Created ruleset kit" "$out" && test -f "$tmp/calls/POST.json" && ! test -f "$tmp/calls/PUT.json"'

if [ "$fails" -gt 0 ]; then echo "FAIL $fails of $checks protect_main.sh checks"; exit 1; fi
echo "PASS $checks protect_main.sh checks"
