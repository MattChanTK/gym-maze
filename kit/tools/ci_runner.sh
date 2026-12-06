#!/bin/bash
# Pick where a CI job runs: your self-hosted Mac when it is online, GitHub-hosted otherwise.
#   kit/tools/ci_runner.sh pick    # prints runs_on=<json>; appends it to $GITHUB_OUTPUT when set
# Run by the `where` job of templates/core/.github/workflows/tests.yml (GitHub-hosted, a few seconds).
# Inputs (env, set by the workflow):
#   KIT_MAC_RUNNER           runner label (repo Actions variable). Empty: GitHub-hosted.
#   CI_RUNNER_PRIVATE        "true" when the repo is private. Anything else: GitHub-hosted.
#   CI_RUNNER_REPO           owner/repo
#   CI_RUNNER_HEAD_REPO      PR head owner/repo (empty on push). Another repo (a fork): GitHub-hosted.
#   CI_RUNNER_ON_GITHUB      "true" when the PR has the ci-on-github label: GitHub-hosted.
#   KIT_RUNNER_STATUS_TOKEN  fine-grained token, this repo only, Administration: read. Empty: GitHub-hosted,
#                            with a warning (fail safe: never send jobs to a runner nobody checked).
#                            Set: the Mac only when a runner with the label is online; offline, API error or
#                            bad answer: GitHub-hosted.
# Never prints the token.
set -uo pipefail
gh=${KIT_GH:-gh}
hosted='"ubuntu-latest"'

say() { echo "ci_runner: $*" >&2; }
out() {
    echo "runs_on=$1"
    [ -z "${GITHUB_OUTPUT:-}" ] || echo "runs_on=$1" >> "$GITHUB_OUTPUT"
    exit 0
}

pick() {
    local label=${KIT_MAC_RUNNER:-} repo=${CI_RUNNER_REPO:-} head=${CI_RUNNER_HEAD_REPO:-} mac lines
    [ "${CI_RUNNER_PRIVATE:-}" = true ] || { say "repo is not private: GitHub-hosted"; out "$hosted"; }
    [ -n "$label" ] || { say "KIT_MAC_RUNNER not set: GitHub-hosted"; out "$hosted"; }
    [ "${CI_RUNNER_ON_GITHUB:-}" != true ] || { say "ci-on-github label: GitHub-hosted"; out "$hosted"; }
    [[ "$label" =~ ^[A-Za-z0-9._-]+$ ]] || { say "KIT_MAC_RUNNER '$label' is not a plain label: GitHub-hosted"; out "$hosted"; }
    [[ "$repo" =~ ^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$ ]] || { say "no repo name: GitHub-hosted"; out "$hosted"; }
    [ -z "$head" ] || [ "$head" = "$repo" ] || { say "PR from $head (a fork): GitHub-hosted"; out "$hosted"; }
    mac="[\"self-hosted\",\"macOS\",\"$label\"]"
    if [ -z "${KIT_RUNNER_STATUS_TOKEN:-}" ]; then
        echo "::warning::KIT_RUNNER_STATUS_TOKEN not set: can't check runner '$label' is online, so GitHub-hosted. Add the secret (kit guide: CI)."
        out "$hosted"
    fi
    # One line per runner: status<TAB>label,label,...
    if ! lines=$(GH_TOKEN=$KIT_RUNNER_STATUS_TOKEN "$gh" api "repos/$repo/actions/runners?per_page=100" \
            --jq '.runners[] | [.status, ([.labels[].name] | join(","))] | @tsv' 2>/dev/null); then
        say "could not read runners (token scope or API error): GitHub-hosted"
        out "$hosted"
    fi
    while IFS=$'\t' read -r status labels; do
        [ "$status" = online ] || continue
        case ",$labels," in *",$label,"*) say "runner '$label' is online: self-hosted"; out "$mac" ;; esac
    done <<< "$lines"
    say "no online runner with label '$label': GitHub-hosted"
    out "$hosted"
}

case "${1:-}" in
    pick) pick ;;
    *) sed -n '3p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2 ;;
esac
