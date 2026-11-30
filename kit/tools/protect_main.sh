#!/bin/bash
# Apply a branch ruleset: block deletion and force-push, require status checks, no bypass.
#   kit/tools/protect_main.sh              dry-run (default): print the proposed ruleset, write nothing
#   kit/tools/protect_main.sh --apply      create or strengthen the ruleset
# Optional owner/repo (otherwise taken from origin). Checks: KIT_REQUIRED_CHECKS, comma or newline
# separated (default: tests, swift ready). Branch: KIT_MAIN_BRANCH (default main).
# Ruleset name: KIT_RULESET_NAME (default kit). Never weakens an existing kit ruleset: unions
# required checks, keeps stricter pull-request rules, never adds a bypass, never edits a
# ruleset with a different name. On HTTP 403, says this plan does not enforce rulesets.
set -euo pipefail
source "$(dirname "$0")/lib.sh"
gh=${KIT_GH:-gh}

apply=0
repo=
usage() { sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }

for a in "$@"; do
    case "$a" in
        --apply) apply=1 ;;
        --help|-h) usage ;;
        --*) echo "protect_main.sh: unknown option $a (try --help)" >&2; exit 2 ;;
        *)
            [ -z "$repo" ] || { echo "protect_main.sh: unexpected argument $a" >&2; exit 2; }
            repo=$a
            ;;
    esac
done

repo_of_url() {
    local u=${1%/}
    u=${u%.git}
    u=${u//://}
    local rest=${u%/*}
    echo "${rest##*/}/${u##*/}"
}

if [ -z "$repo" ]; then
    url=$(git remote get-url origin 2>/dev/null) || { echo "protect_main.sh: no origin remote; pass owner/repo" >&2; exit 2; }
    repo=$(repo_of_url "$url")
fi
case "$repo" in
    */*) ;;
    *) echo "protect_main.sh: repo must be owner/repo (got $repo)" >&2; exit 2 ;;
esac

branch=${KIT_MAIN_BRANCH:-main}
name=${KIT_RULESET_NAME:-kit}
checks=${KIT_REQUIRED_CHECKS:-$'tests\nswift ready'}

tmp=$(mktemp -d "${TMPDIR:-/tmp}/kit-protect.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
printf '%s\n' "$checks" > "$tmp/checks.txt"

# Fetch existing rulesets. 403 means the plan cannot enforce them.
set +e
"$gh" api --include "repos/$repo/rulesets" > "$tmp/list.raw" 2>"$tmp/list.err"
list_st=$?
set -e
if grep -qE 'HTTP/[^ ]+ 403\b|^gh: .*403' "$tmp/list.raw" "$tmp/list.err" 2>/dev/null \
    || { [ "$list_st" -ne 0 ] && grep -qiE '403|Forbidden' "$tmp/list.raw" "$tmp/list.err" 2>/dev/null; }; then
    echo "protect_main.sh: GitHub returned 403. This plan does not enforce rulesets (private repositories need a paid plan for a ruleset to take effect)."
    exit 1
fi
if [ "$list_st" -ne 0 ]; then
    echo "protect_main.sh: could not list rulesets for $repo:" >&2
    cat "$tmp/list.err" "$tmp/list.raw" >&2
    exit 1
fi
# Strip headers; body starts after the first blank line.
python3 -c '
import sys
raw = open(sys.argv[1]).read()
parts = raw.split("\r\n\r\n", 1)
if len(parts) == 1:
    parts = raw.split("\n\n", 1)
body = parts[1] if len(parts) == 2 else parts[0]
open(sys.argv[2], "w").write(body)
' "$tmp/list.raw" "$tmp/list.json"

python3 - "$tmp/list.json" "$tmp/id" "$name" <<'PY'
import json, sys
path, out, name = sys.argv[1], sys.argv[2], sys.argv[3]
data = json.load(open(path))
if not isinstance(data, list):
    data = data.get("rulesets") or data.get("data") or []
match = next((r for r in data if (r or {}).get("name") == name), None)
open(out, "w").write(str((match or {}).get("id") or ""))
PY
ruleset_id=$(cat "$tmp/id")

echo '{}' > "$tmp/existing.json"
if [ -n "$ruleset_id" ]; then
    set +e
    "$gh" api --include "repos/$repo/rulesets/$ruleset_id" > "$tmp/one.raw" 2>"$tmp/one.err"
    one_st=$?
    set -e
    if grep -qE 'HTTP/[^ ]+ 403\b' "$tmp/one.raw" 2>/dev/null || { [ "$one_st" -ne 0 ] && grep -qiE '403|Forbidden' "$tmp/one.raw" "$tmp/one.err" 2>/dev/null; }; then
        echo "protect_main.sh: GitHub returned 403. This plan does not enforce rulesets (private repositories need a paid plan for a ruleset to take effect)."
        exit 1
    fi
    [ "$one_st" -eq 0 ] || { echo "protect_main.sh: could not read ruleset $ruleset_id" >&2; cat "$tmp/one.err" >&2; exit 1; }
    python3 -c '
import sys
raw = open(sys.argv[1]).read()
parts = raw.split("\r\n\r\n", 1)
if len(parts) == 1:
    parts = raw.split("\n\n", 1)
open(sys.argv[2], "w").write(parts[1] if len(parts) == 2 else parts[0])
' "$tmp/one.raw" "$tmp/existing.json"
fi

python3 - "$tmp/existing.json" "$tmp/checks.txt" "$branch" "$name" "$tmp/payload.json" <<'PY'
import json, sys
existing_path, checks_path, branch, name, out = sys.argv[1:]
existing = json.load(open(existing_path)) or {}
wanted = []
for line in open(checks_path):
    for part in line.replace(",", "\n").splitlines():
        part = part.strip()
        if part and part not in wanted:
            wanted.append(part)
if not wanted:
    sys.exit("protect_main.sh: KIT_REQUIRED_CHECKS is empty")

def rule_map(rules):
    return {r.get("type"): r for r in (rules or []) if r.get("type")}

rules = list(existing.get("rules") or [])
by = rule_map(rules)

for typ in ("deletion", "non_fast_forward"):
    if typ not in by:
        rules.append({"type": typ})
        by = rule_map(rules)

have = []
params = {}
if "required_status_checks" in by:
    params = dict((by["required_status_checks"].get("parameters") or {}))
    for item in params.get("required_status_checks") or []:
        ctx = item.get("context") if isinstance(item, dict) else item
        if ctx and ctx not in have:
            have.append(ctx)
for ctx in wanted:
    if ctx not in have:
        have.append(ctx)
params["required_status_checks"] = [{"context": c} for c in have]
if params.get("strict_required_status_checks_policy") is True:
    params["strict_required_status_checks_policy"] = True
else:
    params.setdefault("strict_required_status_checks_policy", False)
params.setdefault("do_not_enforce_on_create", False)
rules = [r for r in rules if r.get("type") != "required_status_checks"]
rules.append({"type": "required_status_checks", "parameters": params})

pr = {
    "type": "pull_request",
    "parameters": {
        "required_approving_review_count": 0,
        "dismiss_stale_reviews_on_push": False,
        "required_reviewers": [],
        "require_code_owner_review": False,
        "require_last_push_approval": False,
        "required_review_thread_resolution": False,
    },
}
existing_by = rule_map(existing.get("rules") or [])
if "pull_request" in existing_by:
    old = dict((existing_by["pull_request"].get("parameters") or {}))
    newp = dict(pr["parameters"])
    newp["required_approving_review_count"] = max(
        int(old.get("required_approving_review_count") or 0),
        int(newp["required_approving_review_count"] or 0),
    )
    for flag in (
        "dismiss_stale_reviews_on_push",
        "require_code_owner_review",
        "require_last_push_approval",
        "required_review_thread_resolution",
    ):
        if old.get(flag) is True:
            newp[flag] = True
    if old.get("required_reviewers"):
        newp["required_reviewers"] = list(old["required_reviewers"])
    pr["parameters"] = newp
rules = [r for r in rules if r.get("type") != "pull_request"]
rules.append(pr)

known = {"deletion", "non_fast_forward", "required_status_checks", "pull_request"}
have_types = {x.get("type") for x in rules}
for r in existing.get("rules") or []:
    typ = r.get("type")
    if typ and typ not in known and typ not in have_types:
        rules.append(r)
        have_types.add(typ)

payload = {
    "name": name,
    "target": "branch",
    "enforcement": "active",
    "bypass_actors": [],
    "conditions": {"ref_name": {"include": [f"refs/heads/{branch}"], "exclude": []}},
    "rules": rules,
}
json.dump(payload, open(out, "w"), indent=2)
json.dump(payload, sys.stdout, indent=2)
print()
PY

if [ "$apply" = 0 ]; then
    if [ -n "$ruleset_id" ]; then
        echo "dry-run: would update ruleset $ruleset_id ($name) on $repo (nothing written)"
    else
        echo "dry-run: would create ruleset $name on $repo (nothing written)"
    fi
    exit 0
fi

if [ -n "$ruleset_id" ]; then
    "$gh" api --method PUT "repos/$repo/rulesets/$ruleset_id" --input "$tmp/payload.json" >/dev/null
    echo "Updated ruleset $name ($ruleset_id) on $repo"
else
    "$gh" api --method POST "repos/$repo/rulesets" --input "$tmp/payload.json" >/dev/null
    echo "Created ruleset $name on $repo"
fi
