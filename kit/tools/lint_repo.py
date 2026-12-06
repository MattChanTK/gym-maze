#!/usr/bin/env python3
"""Repo lints for tools and docs.

    python3 kit/tools/lint_repo.py              # all checks
    python3 kit/tools/lint_repo.py heavy        # unguarded xcodebuild / simctl / check_layouts.sh
    python3 kit/tools/lint_repo.py bash32       # macOS shell traps: unguarded "${arr[@]}" under bash 3.2 set -u,
                                               # "$(… wc -l)" compared as text (BSD wc pads with spaces)
    python3 kit/tools/lint_repo.py changelog    # changelog date headings and backlog-only entries
    python3 kit/tools/lint_repo.py workflows    # every run: step of a job that can run on the self-hosted runner
                                               # goes through kit/tools/lane.sh (quick, light or heavy), so the
                                               # QA dashboard shows it and it queues with local runs

Prints one line per finding and exits 1 if any are found.

Settings (kit.env), all optional:
  KIT_LINT_SHELL_DIRS        space-separated dirs of .sh files (default: tools kit/tools kit/ios kit/ops)
  KIT_LINT_HEAVY_ALLOW       extra relative paths that may call the real binaries
  KIT_LINT_CHANGELOG         path of the changelog (default: docs/CHANGELOG.md; skipped if missing)
  KIT_LINT_CHANGELOG_POINTER text that must appear in the changelog preamble (unset: no check)
"""
import argparse
import os
import re
import sys

# This file lives at <project>/kit/tools/lint_repo.py.
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DEFAULT_SHELL_DIRS = "tools kit/tools kit/ios kit/ops"

HEAVY_ALLOWLIST = {
    "kit/ios/xcodebuild.sh",
    "kit/ios/simctl.sh",
    "kit/ios/select_xcode.sh",   # only xcodebuild -version / xcode-select; runs in a quick slot, no build
    "kit/tools/lane.sh",
    "kit/tools/lint_repo.py",
    "kit/tools/test_lint_repo.py",
}

XCODEBUILD_CMD = re.compile(r'(?<![\w./-])xcodebuild(?![\w.-])')
SIMCTL_CMD = re.compile(r'(?:(?<![\w./-])xcrun\s+simctl(?![\w.-]))|(?:(?<![\w./-])(?<!xcrun\s)simctl(?![\w.-]))')
CHECK_LAYOUTS_CMD = re.compile(r'(?<![\w./-])check_layouts\.sh(?![\w.-])')

UNGUARDED_AT = re.compile(r'\$\{([A-Za-z_][A-Za-z0-9_]*)\[@\]\}')
GUARDED_AT = re.compile(r'\$\{([A-Za-z_][A-Za-z0-9_]*)\[@\]\+')
GUARDED_IDIOM = re.compile(
    r'\$\{[A-Za-z_][A-Za-z0-9_]*\[@\]\+"\$\{[A-Za-z_][A-Za-z0-9_]*\[@\]\}"\}'
)

# "$(… | wc -l)" compared as a string: BSD wc prints "       3", so [ "$(… | wc -l)" = 3 ] is false on macOS.
_SUB = r'"\$\((?:[^()]|\([^()]*\))*?\bwc\s+-l\b(?:[^()]|\([^()]*\))*?\)"'
WC_STRING_CMP = re.compile(r'(?:' + _SUB + r'\s*(?:==?|!=)\s)|(?:\s(?:==?|!=)\s*' + _SUB + r')')

# Date headings: "## 2026-11-29 Title" (a colon after the date is also fine).
ENTRY_HEADING = re.compile(r'^## (\d{4}-\d{2}-\d{2}):? (.+)\s*$')
BACKLOG_NOISE = re.compile(
    r'(?i)(\bfiled(?:\s+a)?\s+ticket\b|\badded to the backlog\b|\bbacklog addition\b|'
    r'\bfiled (?:this |it |them )?(?:in|into) (?:the )?backlog\b|'
    r'\badded (?:a |this |an )?ticket to (?:the )?backlog\b)'
)


def repo_path(*parts):
    return os.path.join(ROOT, *parts)


def read(path):
    with open(path, encoding="utf-8", errors="replace") as fh:
        return fh.read()


def rel(path):
    return os.path.relpath(path, ROOT).replace(os.sep, "/")


def heavy_allowlist():
    allow = set(HEAVY_ALLOWLIST)
    extra = os.environ.get("KIT_LINT_HEAVY_ALLOW", "")
    for part in extra.replace(",", " ").split():
        allow.add(part)
    return allow


def shell_dirs():
    raw = os.environ.get("KIT_LINT_SHELL_DIRS", DEFAULT_SHELL_DIRS)
    return [p for p in raw.split() if p]


def strip_comment_shell(line):
    """Drop an unquoted # comment. Keep the code side."""
    in_s = in_d = False
    escape = False
    for i, ch in enumerate(line):
        if escape:
            escape = False
            continue
        if ch == "\\" and in_d:
            escape = True
            continue
        if ch == "'" and not in_s:
            in_s = not in_s
        elif ch == '"' and not in_s:
            in_d = not in_d
        elif ch == "#" and not in_s and not in_d:
            return line[:i]
    return line


def _in_quotes(code, index):
    """True if code[index] is inside single or double quotes."""
    in_s = in_d = False
    escape = False
    for i, ch in enumerate(code):
        if i == index:
            return in_s or in_d
        if escape:
            escape = False
            continue
        if ch == "\\" and in_d:
            escape = True
            continue
        if ch == "'" and not in_d:
            in_s = not in_s
        elif ch == '"' and not in_s:
            in_d = not in_d
    return False


def find_shell_files():
    for folder in shell_dirs():
        tools = repo_path(folder)
        if not os.path.isdir(tools):
            continue
        for name in sorted(os.listdir(tools)):
            if name.endswith(".sh"):
                yield os.path.join(tools, name)


def find_doc_files():
    docs = repo_path("docs")
    if os.path.isdir(docs):
        for dirpath, _, files in os.walk(docs):
            for name in files:
                if name.endswith(".md"):
                    yield os.path.join(dirpath, name)
    seen = set()
    for name in ("AGENTS.md", "CLAUDE.md", "README.md"):   # CLAUDE.md is usually a link to AGENTS.md: check once
        path = repo_path(name)
        if os.path.isfile(path) and os.path.realpath(path) not in seen:
            seen.add(os.path.realpath(path))
            yield path


JOB_KEY = re.compile(r'^  ([A-Za-z0-9_-]+):\s*(?:#.*)?$')
RUN_KEY = re.compile(r'^(\s*)(?:-\s+)?run:\s*(.*)$')
SELF_HOSTED = re.compile(r'self-hosted|KIT_MAC_RUNNER|outputs\.runs_on')   # outputs.runs_on: picked by ci_runner.sh


def find_workflow_files():
    """The repo's .github/workflows, plus dev-kit's own templates/*/.github/workflows."""
    dirs = [repo_path(".github", "workflows")]
    templates = repo_path("templates")
    if os.path.isdir(templates):
        dirs += [os.path.join(templates, t, ".github", "workflows") for t in sorted(os.listdir(templates))]
    for d in dirs:
        if os.path.isdir(d):
            for name in sorted(os.listdir(d)):
                if name.endswith((".yml", ".yaml")):
                    yield os.path.join(d, name)


def workflow_jobs(text):
    """[(job, first line number, lines)] for each job under the top-level jobs: key."""
    jobs, cur, in_jobs = [], None, False
    for no, line in enumerate(text.splitlines(), 1):
        if re.match(r'^\S', line):
            in_jobs = line.rstrip().startswith("jobs:")
            cur = None
            continue
        m = JOB_KEY.match(line) if in_jobs else None
        if m:
            cur = (m.group(1), no, [])
            jobs.append(cur)
        elif cur is not None:
            cur[2].append((no, line))
    return jobs


def run_steps(lines):
    """[(line number, script text)] for each run: in a job's lines (block scalars included)."""
    steps = []
    for i, (no, line) in enumerate(lines):
        m = RUN_KEY.match(line)
        if not m:
            continue
        indent, value = len(m.group(1)), m.group(2).strip()
        body = [value]
        if value[:1] in ("|", ">"):
            for _, nxt in lines[i + 1:]:
                if nxt.strip() and len(nxt) - len(nxt.lstrip()) <= indent + (2 if line.lstrip().startswith("-") else 0):
                    break
                body.append(nxt)
        steps.append((no, "\n".join(body)))
    return steps


def lint_workflows(paths=None):
    """A job that can run on the self-hosted runner must run each step's work through lane.sh."""
    findings = []
    for path in (paths if paths is not None else find_workflow_files()):
        for job, _, lines in workflow_jobs(read(path)):
            runs_on = " ".join(l for _, l in lines if "runs-on:" in l)
            if not SELF_HOSTED.search(runs_on):
                continue
            for no, body in run_steps(lines):
                if "lane.sh" not in body:
                    findings.append(f"{rel(path)}:{no}: job '{job}' can run on the self-hosted runner; "
                                    "run this step through kit/tools/lane.sh quick|light|heavy")
    return findings


def lint_heavy(paths=None):
    """Find direct xcodebuild / simctl / check_layouts.sh invocations."""
    findings = []
    allow = heavy_allowlist()
    if paths is None:
        paths = list(find_shell_files()) + list(find_doc_files())
    for path in paths:
        loc = rel(path)
        if loc in allow:
            continue
        text = read(path)
        in_fence = False
        fence_lang = ""
        for i, raw in enumerate(text.splitlines(), 1):
            line = raw
            if loc.endswith(".md"):
                if line.startswith("```"):
                    if in_fence:
                        in_fence = False
                        fence_lang = ""
                    else:
                        in_fence = True
                        fence_lang = line[3:].strip().split()[0] if line[3:].strip() else ""
                    continue
                if not in_fence:
                    stripped = line.lstrip()
                    if stripped.startswith("$ "):
                        line = stripped[2:]
                    else:
                        continue
                elif fence_lang and fence_lang not in ("bash", "sh", "shell", "zsh"):
                    continue
            code = strip_comment_shell(line)
            for pat, label, skip_if in (
                (XCODEBUILD_CMD, "xcodebuild", lambda c, m: "kit/ios/xcodebuild.sh" in c[max(0, m.start()-20):m.end()+3]),
                (SIMCTL_CMD, "simctl", lambda c, m: "kit/ios/simctl.sh" in c[max(0, m.start()-20):m.end()+3]),
                (CHECK_LAYOUTS_CMD, "check_layouts.sh", lambda c, m: "kit/ios/check_layouts.sh" in c[max(0, m.start()-32):m.end()+3]),
            ):
                for m in pat.finditer(code):
                    if skip_if(code, m):
                        continue
                    if _in_quotes(code, m.start()):
                        continue
                    findings.append(f"{loc}:{i}: unguarded {label} call (use the kit/ios/ wrapper)")
    return findings


def lint_bash32(paths=None):
    """Find macOS shell traps: unguarded "${arr[@]}" (bash 3.2) and wc -l output compared as text (BSD wc)."""
    findings = []
    if paths is None:
        paths = list(find_shell_files())
    for path in paths:
        loc = rel(path)
        for i, raw in enumerate(read(path).splitlines(), 1):
            code = strip_comment_shell(raw)
            # Mask the full bash 3.2 idiom first; a prefix-only mask would leave the inner ${arr[@]}.
            masked = GUARDED_IDIOM.sub(lambda m: " " * len(m.group(0)), code)
            for m in UNGUARDED_AT.finditer(masked):
                name = m.group(1)
                idiom = "${" + name + "[@]+\"${" + name + "[@]}\"}"
                findings.append(
                    '%s:%d: unguarded "${%s[@]}" (bash 3.2 set -u fails when the array is empty; use %s)'
                    % (loc, i, name, idiom)
                )
            for m in WC_STRING_CMP.finditer(code):
                if "tr -d" not in m.group(0):
                    findings.append(
                        '%s:%d: "$(... wc -l)" compared as text (macOS wc pads with spaces; '
                        "use -eq, or pipe through tr -d ' ')" % (loc, i)
                    )
    return findings


def changelog_path():
    return os.environ.get("KIT_LINT_CHANGELOG") or repo_path("docs", "CHANGELOG.md")


def lint_changelog(path=None):
    """Date headings in the changelog, and no backlog-filing-only entries.

    A heading may be '## YYYY-MM-DD Title' or '## YYYY-MM-DD: Title'. If the file
    is missing, this check is skipped. Set KIT_LINT_CHANGELOG_POINTER to require
    that text in the preamble (for unbuilt work).
    """
    path = path or changelog_path()
    if not os.path.isfile(path):
        return []
    loc = rel(path)
    text = read(path)
    findings = []
    if not text.startswith("# Changelog"):
        findings.append(f"{loc}:1: changelog must start with '# Changelog'")
        return findings
    parts = re.split(r"(?m)^(?=## )", text, maxsplit=1)
    preamble = parts[0]
    rest = parts[1] if len(parts) == 2 else ""
    pointer = os.environ.get("KIT_LINT_CHANGELOG_POINTER")
    if pointer and pointer not in preamble:
        findings.append(f"{loc}: preamble should point at {pointer} for unbuilt work")
    if not rest:
        findings.append(f"{loc}: no dated entries")
        return findings
    entries = re.split(r"(?m)^(?=## )", rest)
    for entry in entries:
        if not entry.strip():
            continue
        first = entry.splitlines()[0]
        if first.startswith("## Unreleased"):
            continue
        m = ENTRY_HEADING.match(first)
        if not m:
            findings.append(f"{loc}: bad entry heading: {first!r} (want '## YYYY-MM-DD Title')")
            continue
        date, title = m.group(1), m.group(2)
        body = "\n".join(entry.splitlines()[1:])
        if BACKLOG_NOISE.search(title) or BACKLOG_NOISE.search(body):
            findings.append(
                f"{loc}: entry '{date} {title}' looks like a backlog filing, not a shipped change"
            )
    return findings


def main(argv):
    parser = argparse.ArgumentParser(description="Lint tools and docs for ops rules.")
    parser.add_argument("check", nargs="?", default="all", choices=["all", "heavy", "bash32", "changelog", "workflows"])
    args = parser.parse_args(argv)
    findings = []
    if args.check in ("all", "heavy"):
        findings.extend(lint_heavy())
    if args.check in ("all", "bash32"):
        findings.extend(lint_bash32())
    if args.check in ("all", "changelog"):
        findings.extend(lint_changelog())
    if args.check in ("all", "workflows"):
        findings.extend(lint_workflows())
    for line in findings:
        print(line)
    if findings:
        print(f"FAIL {len(findings)} lint_repo findings")
        return 1
    print("PASS lint_repo")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
