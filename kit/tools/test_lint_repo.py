#!/usr/bin/env python3
"""Behavior of kit/tools/lint_repo.py: catches unguarded calls, empty arrays, backlog entries."""
import os
import sys
import tempfile
import textwrap

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lint_repo as lo

# Fixtures assume lint defaults. A project's kit.env may export KIT_LINT_*.
for _k in list(os.environ):
    if _k.startswith("KIT_LINT_"):
        del os.environ[_k]

count = 0
failures = 0


def test(name, pred):
    global count, failures
    count += 1
    if pred:
        return
    failures += 1
    print("FAIL", name)


def write(tmp, rel, text):
    path = os.path.join(tmp, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        fh.write(text)
    return path


with tempfile.TemporaryDirectory() as tmp:
    lo.ROOT = tmp
    bad = write(tmp, "tools/rogue.sh", "#!/bin/bash\nxcodebuild -project App.xcodeproj build\n")
    okw = write(tmp, "tools/ok.sh", "#!/bin/bash\nkit/ios/xcodebuild.sh -project App.xcodeproj build\n")
    quoted = write(tmp, "tools/mention.sh", '#!/bin/bash\necho "unsigned Debug xcodebuild"\n')
    sim = write(tmp, "tools/sim.sh", "#!/bin/bash\nxcrun simctl list\n")
    findings = lo.lint_heavy([bad, okw, quoted, sim])
    test("flags a raw xcodebuild call", any("rogue.sh" in f and "xcodebuild" in f for f in findings))
    test("allows kit/ios/xcodebuild.sh", not any("ok.sh" in f for f in findings))
    test("ignores xcodebuild inside quotes", not any("mention.sh" in f for f in findings))
    test("flags xcrun simctl", any("sim.sh" in f and "simctl" in f for f in findings))
    via = write(tmp, "tools/via.sh", "#!/bin/bash\nkit/ios/simctl.sh list\n")
    layouts = write(tmp, "tools/oklayouts.sh", "#!/bin/bash\nkit/ios/check_layouts.sh --set alpha\n")
    raw_lay = write(tmp, "tools/barelayouts.sh", "#!/bin/bash\ncheck_layouts.sh --set alpha\n")
    findings2 = lo.lint_heavy([via, layouts, raw_lay])
    test("allows kit/ios/simctl.sh", not any("via.sh" in f for f in findings2))
    test("allows kit/ios/check_layouts.sh", not any("oklayouts.sh" in f for f in findings2))
    test("flags a bare check_layouts.sh", any("barelayouts.sh" in f for f in findings2))

    unguarded = write(tmp, "tools/empty.sh", '#!/bin/bash\nset -u\nfor x in "${arr[@]}"; do echo "$x"; done\n')
    guarded = write(tmp, "tools/safe.sh", '#!/bin/bash\nset -u\nfor x in "${arr[@]+"${arr[@]}"}"; do echo "$x"; done\n')
    length = write(tmp, "tools/len.sh", '#!/bin/bash\necho ${#arr[@]}\n')
    f3 = lo.lint_bash32([unguarded, guarded, length])
    test("flags unguarded array expansion", any("empty.sh" in f for f in f3))
    test("allows the bash 3.2 idiom", not any("safe.sh" in f for f in f3))
    test("allows ${#arr[@]}", not any("len.sh" in f for f in f3))

    wc_bad = write(tmp, "tools/wcbad.sh", '#!/bin/bash\n[ "$(ls x | wc -l)" = 1 ] && echo one\n')
    wc_bad2 = write(tmp, "tools/wcbad2.sh", '#!/bin/bash\nif [ 2 != "$(grep -c y z | wc -l)" ]; then :; fi\n')
    wc_tr = write(tmp, "tools/wctr.sh", '#!/bin/bash\n[ "$(ls x | wc -l | tr -d \' \')" = 1 ] && echo one\n')
    wc_eq = write(tmp, "tools/wceq.sh", '#!/bin/bash\n[ "$(ls x | wc -l)" -eq 1 ] && echo one\necho "$(ls | wc -l) files"\n')
    f4 = lo.lint_bash32([wc_bad, wc_bad2, wc_tr, wc_eq])
    test("flags wc -l compared as text", any("wcbad.sh" in f for f in f4) and any("wcbad2.sh" in f for f in f4))
    test("allows wc -l with tr -d, -eq, or printed", not any(n in f for f in f4 for n in ("wctr.sh", "wceq.sh")))

    good = write(tmp, "docs/CHANGELOG.md", textwrap.dedent("""\
        # Changelog

        Newest first.

        ## 2026-11-29 Added a worktree helper

        - Agents run tests in a clone, not the protected checkout.
        """))
    test("a shipped changelog entry passes", lo.lint_changelog(good) == [])

    colon = write(tmp, "docs/CHANGELOG.md", textwrap.dedent("""\
        # Changelog

        Newest first.

        ## 2026-11-29: Added a worktree helper

        - Agents run tests in a clone, not the protected checkout.
        """))
    test("a colon after the date is fine", lo.lint_changelog(colon) == [])

    unreleased = write(tmp, "docs/CHANGELOG.md", textwrap.dedent("""\
        # Changelog

        ## Unreleased
        - In progress.

        ## 2026-11-29 Added a worktree helper

        - Shipped.
        """))
    test("an Unreleased heading is skipped", lo.lint_changelog(unreleased) == [])

    noise = write(tmp, "docs/CHANGELOG.md", textwrap.dedent("""\
        # Changelog

        Newest first.

        ## 2026-11-29 Filed ticket OPS-999

        - Filed a ticket and added it to the backlog.
        """))
    f4 = lo.lint_changelog(noise)
    test("a backlog-filing entry fails", any("backlog filing" in f for f in f4))

    badhead = write(tmp, "docs/CHANGELOG.md", textwrap.dedent("""\
        # Changelog

        Newest first.

        ## Next: something
        """))
    f5 = lo.lint_changelog(badhead)
    test("a bad heading fails", any("bad entry heading" in f for f in f5))

    missing = os.path.join(tmp, "docs", "NOPE.md")
    test("a missing changelog is skipped", lo.lint_changelog(missing) == [])

    pointed = write(tmp, "docs/CHANGELOG.md", textwrap.dedent("""\
        # Changelog

        See BACKLOG.md for unbuilt work.

        ## 2026-11-29 Added a worktree helper

        - Shipped.
        """))
    os.environ["KIT_LINT_CHANGELOG_POINTER"] = "BACKLOG.md"
    test("pointer present passes", lo.lint_changelog(pointed) == [])
    bare = write(tmp, "docs/CHANGELOG.md", textwrap.dedent("""\
        # Changelog

        Newest first.

        ## 2026-11-29 Added a worktree helper

        - Shipped.
        """))
    f6 = lo.lint_changelog(bare)
    test("missing pointer fails when configured", any("BACKLOG.md" in f for f in f6))
    del os.environ["KIT_LINT_CHANGELOG_POINTER"]

with tempfile.TemporaryDirectory() as tmp:
    lo.ROOT = tmp
    wf = write(tmp, ".github/workflows/ci.yml", textwrap.dedent("""\
        name: ci
        on: push
        jobs:
          mac:
            runs-on: ${{ vars.KIT_MAC_RUNNER != '' && fromJSON('["self-hosted"]') || 'ubuntu-latest' }}
            steps:
              - uses: actions/checkout@v4
              - run: kit/tools/lane.sh quick -- kit/ios/swift_gate.sh ci-check
              - name: block
                run: |
                  set -e
                  kit/tools/lane.sh heavy -- make
              - run: tools/rogue.sh
              - name: rogue block
                run: |
                  echo one
                  tools/rogue.sh
              - run: echo after
          cloud:
            runs-on: ubuntu-latest
            steps:
              - run: tools/fine-in-the-cloud.sh
        """))
    f7 = lo.lint_workflows([wf])
    test("workflows: Mac job steps without lane.sh are flagged, lane steps and cloud jobs pass",
         [f.split(":")[1] for f in f7] == ["13", "15", "18"] and all("'mac'" in f for f in f7))
    test("workflows: found under .github/workflows", list(lo.find_workflow_files()) == [wf])
    picked = write(tmp, ".github/workflows/picked.yml", textwrap.dedent("""\
        name: picked
        on: push
        jobs:
          tests:
            runs-on: ${{ needs.where.outputs.runs_on && fromJSON(needs.where.outputs.runs_on) || 'ubuntu-latest' }}
            steps:
              - run: tools/rogue.sh
        """))
    test("workflows: a job whose runner ci_runner.sh picks counts as self-hosted",
         len(lo.lint_workflows([picked])) == 1)

# Self-check the kit tree (no project changelog required).
lo.ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
test("kit tools and docs pass heavy", lo.lint_heavy() == [])
test("kit tools pass bash32", lo.lint_bash32() == [])
# dev-kit's own workflow templates are checked by tests/test_workflow_templates.py (dev-kit only, never vendored).

print(f"{'PASS' if failures == 0 else 'FAIL'} {count} lint_repo tests" + (f" ({failures} failed)" if failures else ""))
raise SystemExit(1 if failures else 0)
