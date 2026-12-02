"""Tests for kit/tools/layout_rules.py with made-up frames."""
import json
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import layout_rules as lr  # noqa: E402

count = failures = 0


def test(name, fn):
    global count, failures
    count += 1
    try:
        ok = fn()
    except Exception as e:  # noqa: BLE001
        ok = False
        name += f": {e!r}"
    if not ok:
        failures += 1
        print("FAIL", name)


def f(i, x, y, w, h):
    return {"id": i, "x": x, "y": y, "width": w, "height": h}


# Screen 400x800; preview fills it. A pill flush right, a chip flush left, a centered card.
DUMP = {"token": "T", "frames": [
    f("preview", 0, 0, 400, 800), f("pill.help", 356, 100, 44, 44), f("pill.more", 356, 150, 44, 30),
    f("chip.one", 0, 300, 120, 40), f("card", 10, 600, 380, 100), f("picture", 10, 706, 100, 60)]}
RULES = {"container": "preview", "states": {"home": {
    "required": ["pill.*", "card"], "hidden": ["sheet"],
    "flush": [{"ids": ["pill.*"], "edge": "right"}, {"ids": ["chip.*"], "edge": "left"}],
    "no_overlap": {}, "equal_inset": [{"id": "card"}],
    "gap": [{"above": "card", "below": "picture", "gap": 6}],
    "min_tap": {"ids": ["pill.*"], "size": 44}}}}


def moved(i, **kw):
    d = json.loads(json.dumps(DUMP))
    for fr in d["frames"]:
        if fr["id"] == i:
            fr.update(kw)
    return d


test("a good layout passes, with a tap warning for the short pill", lambda: (
    lambda r: r[0] == [] and len(r[1]) == 1 and "pill.more" in r[1][0])(lr.check(DUMP, RULES, "home")))
test("a pill off the right edge fails", lambda: any("pill.help" in p and "right edge" in p
     for p in lr.check(moved("pill.help", x=340), RULES, "home")[0]))
test("a missing required prefix fails", lambda: "pill.* missing" in lr.check(
    {"frames": [fr for fr in DUMP["frames"] if not fr["id"].startswith("pill.")]}, RULES, "home")[0])
test("a hidden id on screen fails", lambda: "sheet should be hidden" in lr.check(
    {"frames": DUMP["frames"] + [f("sheet", 0, 0, 10, 10)]}, RULES, "home")[0])
test("overlap fails", lambda: any("overlaps" in p for p in lr.check(moved("chip.one", x=0, y=590), RULES, "home")[0]))
test("unequal inset fails", lambda: any("inset" in p for p in lr.check(moved("card", x=30), RULES, "home")[0]))
test("wrong gap fails", lambda: any("under card" in p for p in lr.check(moved("picture", y=730), RULES, "home")[0]))
test("unknown state fails", lambda: lr.check(DUMP, RULES, "nope")[0] == ["no rules for state 'nope'"])

# Turned 90 degrees clockwise (landscapeLeft): screen 800x400, the upright right edge is the screen's bottom.
LAND = {"frames": [f("preview", 0, 0, 800, 400), f("pill.help", 100, 356, 44, 44)]}
SIDE = {"container": "preview", "states": {"s": {"flush": [{"ids": ["pill.*"], "edge": "right"}]}}}
test("landscapeLeft: flush with the screen's bottom is the right edge", lambda: lr.check(LAND, SIDE, "s", "landscapeLeft")[0] == [])
test("portrait reading of the same frames fails", lambda: lr.check(LAND, SIDE, "s", "portrait")[0] != [])
RIGHT = {"frames": [f("preview", 0, 0, 800, 400), f("pill.help", 100, 0, 44, 44)]}
test("landscapeRight: the right edge is the screen's top", lambda: lr.check(RIGHT, SIDE, "s", "landscapeRight")[0] == [])
UPSIDE = {"frames": [f("preview", 0, 0, 400, 800), f("pill.help", 0, 100, 44, 44)]}
test("upside down: the right edge is the screen's left", lambda: lr.check(UPSIDE, SIDE, "s", "portraitUpsideDown")[0] == [])

test("a stale token is not fresh", lambda: not lr.fresh(DUMP, "OTHER") and lr.fresh(DUMP, "T"))


def cli():
    with tempfile.TemporaryDirectory() as d:
        dp, rp = os.path.join(d, "dump.json"), os.path.join(d, "rules.json")
        json.dump(DUMP, open(dp, "w")); json.dump(RULES, open(rp, "w"))
        here = os.path.dirname(os.path.abspath(__file__))
        ok = subprocess.run([sys.executable, os.path.join(here, "layout_rules.py"), "--rules", rp, "--dump", dp,
                             "--state", "home", "--token", "T", "--where", "X"], capture_output=True, text=True)
        stale = subprocess.run([sys.executable, os.path.join(here, "layout_rules.py"), "--rules", rp, "--dump", dp,
                                "--state", "home", "--token", "Z"], capture_output=True, text=True)
        return ok.returncode == 0 and "PASS X" in ok.stdout and stale.returncode == 1 and "stale" in stale.stdout


test("command line: PASS line, and a stale dump fails", cli)

# v1.2.0: one-of, sets/extends, if_present/if_absent, inset value, optional, top_half_only, stamps, probe.
def rules(state_rules, **top):
    return dict({"container": "preview", "states": {"s": state_rules}}, **top)


test("one of: any present passes", lambda: lr.check(DUMP, rules({"required": [["nope", "card"]]}), "s")[0] == [])
test("one of: none present fails", lambda: lr.check(DUMP, rules({"required": [["nope", "gone"]]}), "s")[0]
     == ["none of nope, gone on screen"])
test("extends pulls in a set, lists add up", lambda: (lambda r: r == ["gone missing", "sheet missing"])(
    lr.check(DUMP, rules({"extends": ["base"], "required": ["sheet"]}, sets={"base": {"required": ["gone"]}}), "s")[0]))
test("a set can extend a set", lambda: lr.check(DUMP, rules({"extends": ["a"]}, sets={
    "a": {"extends": ["b"]}, "b": {"required": ["gone"]}}), "s")[0] == ["gone missing"])
test("a set that extends itself is a problem", lambda: "extends itself" in lr.check(DUMP, rules(
    {"extends": ["a"]}, sets={"a": {"extends": ["a"]}}), "s")[0][0])
test("if_present applies when the id is on screen", lambda: lr.check(DUMP, rules(
    {"if_present": {"card": {"hidden": ["chip.*"]}}}), "s")[0] == ["chip.one should be hidden"])
test("if_present skipped when the id is absent", lambda: lr.check(DUMP, rules(
    {"if_present": {"sheet": {"hidden": ["chip.*"]}}}), "s")[0] == [])
test("if_absent applies when the id is absent", lambda: lr.check(DUMP, rules(
    {"if_absent": {"sheet": {"required": ["gone"]}}}), "s")[0] == ["gone missing"])
test("inset value checked when equal", lambda: lr.check(DUMP, rules(
    {"equal_inset": [{"id": "card", "inset": 30}]}), "s")[0] == ["card inset 10pt / 10pt, expected 30pt each (±4)"])
test("inset value passes", lambda: lr.check(DUMP, rules({"equal_inset": [{"id": "card", "inset": 10}]}), "s")[0] == [])
test("optional inset skips a missing id", lambda: lr.check(DUMP, rules(
    {"equal_inset": [{"id": "gone", "optional": True}]}), "s")[0] == [])
test("top_half_only skips a picture low on screen", lambda: lr.check(moved("picture", y=760), rules(
    {"gap": [{"above": "card", "below": "picture", "gap": 6, "top_half_only": True}]}), "s")[0] == [])
TOP = {"frames": [f("preview", 0, 0, 400, 800), f("card", 10, 10, 380, 100), f("picture", 290, 150, 100, 60)]}
test("top_half_only still checks a picture high on screen", lambda: len(lr.check(TOP, rules(
    {"gap": [{"above": "card", "below": "picture", "gap": 6, "top_half_only": True}]}), "s")[0]) == 1)
test("stamps: wrong state or text size", lambda: lr.stamp_problem({"state": "a"}, "b") and
     lr.stamp_problem({"textSize": "large"}, None, "xl") and lr.stamp_problem({}, "b", "xl") is None)
SETTLE = rules({"settle_any": ["picture", "pill.picture"]})
test("probe: fresh, drawn and settled", lambda: lr.probe(DUMP, SETTLE, "s", "T"))
test("probe: not settled", lambda: not lr.probe({"token": "T", "frames": DUMP["frames"][:2]}, SETTLE, "s", "T"))
test("probe: wrong token or text size", lambda: not lr.probe(DUMP, SETTLE, "s", "X")
     and not lr.probe(dict(DUMP, textSize="large"), SETTLE, "s", "T", "xl"))
test("probe: container not drawn", lambda: not lr.probe(moved("preview", width=0), SETTLE, "s", "T"))


def cli_probe():
    with tempfile.TemporaryDirectory() as d:
        dp, rp = os.path.join(d, "dump.json"), os.path.join(d, "rules.json")
        json.dump(dict(DUMP, state="home", textSize="large"), open(dp, "w")); json.dump(RULES, open(rp, "w"))
        here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "layout_rules.py")
        run = lambda *x: subprocess.run([sys.executable, here, "--rules", rp, "--dump", dp, "--token", "T", *x],
                                        capture_output=True, text=True)
        good, bad, wrong = run("--state", "home", "--probe"), run("--state", "home", "--text-size", "xl", "--probe"), \
            run("--state", "home", "--text-size", "xl")
        return good.returncode == 0 and good.stdout == "" and bad.returncode == 1 and "text size" in wrong.stdout


test("command line: --probe, and a dump at another text size fails", cli_probe)
print(f"FAILED {failures} of {count} layout_rules tests" if failures else f"PASS {count} layout_rules tests")
sys.exit(1 if failures else 0)
