#!/usr/bin/env python3
"""Repo lints for tools and docs.

    python3 kit/tools/lint_ops.py              # all checks
    python3 kit/tools/lint_ops.py heavy        # unguarded xcodebuild / simctl / check_layouts.sh
    python3 kit/tools/lint_ops.py bash32       # unguarded "${arr[@]}" under bash 3.2 set -u
    python3 kit/tools/lint_ops.py changelog    # changelog date headings and backlog-only entries

Prints one line per finding and exits 1 if any are found.

Settings (kit.env), all optional:
  KIT_LINT_SHELL_DIRS        space-separated dirs of .sh files (default: tools kit/tools kit/ios)
  KIT_LINT_HEAVY_ALLOW       extra relative paths that may call the real binaries
  KIT_LINT_CHANGELOG         path of the changelog (default: docs/CHANGELOG.md; skipped if missing)
  KIT_LINT_CHANGELOG_POINTER text that must appear in the changelog preamble (unset: no check)
"""
import argparse
import os
import re
import sys

# This file lives at <project>/kit/tools/lint_ops.py.
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DEFAULT_SHELL_DIRS = "tools kit/tools kit/ios"

HEAVY_ALLOWLIST = {
    "kit/ios/xcodebuild.sh",
    "kit/ios/simctl.sh",
    "kit/tools/lane.sh",
    "kit/tools/lint_ops.py",
    "kit/tools/test_lint_ops.py",
}

XCODEBUILD_CMD = re.compile(r'(?<![\w./-])xcodebuild(?![\w.-])')
SIMCTL_CMD = re.compile(r'(?:(?<![\w./-])xcrun\s+simctl(?![\w.-]))|(?:(?<![\w./-])(?<!xcrun\s)simctl(?![\w.-]))')
CHECK_LAYOUTS_CMD = re.compile(r'(?<![\w./-])check_layouts\.sh(?![\w.-])')

UNGUARDED_AT = re.compile(r'\$\{([A-Za-z_][A-Za-z0-9_]*)\[@\]\}')
GUARDED_AT = re.compile(r'\$\{([A-Za-z_][A-Za-z0-9_]*)\[@\]\+')
GUARDED_IDIOM = re.compile(
    r'\$\{[A-Za-z_][A-Za-z0-9_]*\[@\]\+"\$\{[A-Za-z_][A-Za-z0-9_]*\[@\]\}"\}'
)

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
    for name in ("CLAUDE.md", "README.md"):
        path = repo_path(name)
        if os.path.isfile(path):
            yield path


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
    """Find unguarded "${arr[@]}" expansions in shell scripts."""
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
    parser.add_argument("check", nargs="?", default="all", choices=["all", "heavy", "bash32", "changelog"])
    args = parser.parse_args(argv)
    findings = []
    if args.check in ("all", "heavy"):
        findings.extend(lint_heavy())
    if args.check in ("all", "bash32"):
        findings.extend(lint_bash32())
    if args.check in ("all", "changelog"):
        findings.extend(lint_changelog())
    for line in findings:
        print(line)
    if findings:
        print(f"FAIL {len(findings)} lint_ops findings")
        return 1
    print("PASS lint_ops")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
