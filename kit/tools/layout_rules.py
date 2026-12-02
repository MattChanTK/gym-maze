#!/usr/bin/env python3
"""Generic layout check: a screen's element frames (a "dump") against a rules file. Works for any UI that can write
its element frames: an iOS DEBUG build (kit/ios/check_layouts.sh), a web page via Playwright, anything.

Dump (JSON):  {"token": "T", "frames": [{"id": "pill.help", "x": 0, "y": 0, "width": 44, "height": 44}, ...]}
Rules (JSON): {"container": "preview",              # the frame edges are measured against (default: the screen)
               "sets": {"base": {...rules}},        # shared rules a state pulls in with "extends": ["base"]
               "states": {"<state>": {
                   "extends": ["base"],              # lists add up; other keys: the state's own value wins
                   "required": ["a", "pill.*", ["b", "more"]],   # must be on screen ("x.*" = every id starting "x.",
                                                     # at least one; a list = at least one of them)
                   "hidden":   ["b"],                # must not be on screen
                   "flush":    [{"ids": ["pill.*"], "edge": "right", "tol": 4}],   # edge: left/right/top/bottom
                   "no_overlap": {"except": ["preview"], "tol": 1},
                   "equal_inset": [{"id": "card", "axis": "x", "tol": 2}],        # same leftover both sides
                                     # optional: "inset": 10, "inset_tol": 4 (each side); "optional": true (skip if absent)
                   "gap": [{"above": "card", "below": "picture", "gap": 6, "tol": 4}],
                                     # optional: "top_half_only": true (skip when below's top is in the lower half)
                   "match": [{"id": "sheet", "tol": 1}],                          # same frame as the container
                   "min_tap": {"ids": ["pill.*"], "size": 44},                     # warning only
                   "if_present": {"tab.turn": {...rules}},    # extra rules when that id is on screen
                   "if_absent": {"tab.turn": {...rules}},     # extra rules when it isn't
                   "settle_any": ["card", "pill.card"]        # --probe: the dump counts once one of these is drawn
               }}}
A dump may also carry "state" and "textSize"; when it does they must match --state and --text-size.
Edges are upright edges: with --orientation landscapeLeft the UI is turned 90 degrees clockwise, so its right edge
is the screen's bottom (landscapeRight: the top; portraitUpsideDown: the left).

    python3 kit/tools/layout_rules.py --rules layout_rules.json --dump dump.json --state home \
        [--orientation portrait] [--token T] [--text-size S] [--where "iPhone SE / large / portrait / home"] [--probe]
Prints PASS <where>, or FAIL <where>: <problem> per problem (exit 1). WARN lines never fail.
--probe prints nothing: exit 0 once the dump is this shot's (token, state, text size, a drawn container, settle_any).
"""
import argparse
import fnmatch
import json
import sys

ORIENTATIONS = ("portrait", "landscapeLeft", "landscapeRight", "portraitUpsideDown")


def box(frame):
    """(x0, y0, x1, y1), or None when the frame isn't numbers."""
    try:
        x, y, w, h = (float(frame[k]) for k in ("x", "y", "width", "height"))
    except (KeyError, TypeError, ValueError):
        return None
    return (x, y, x + w, y + h)


def frames_by_id(dump):
    raw = dump.get("frames") if isinstance(dump, dict) else None
    found = {}
    for item in raw if isinstance(raw, list) else []:
        if isinstance(item, dict) and isinstance(item.get("id"), str) and box(item) is not None:
            found[item["id"]] = box(item)
    return found


def upright(item, container, orientation):
    """The item's box in the upright UI's coordinates, inside the container: (x0, y0, x1, y1, width, height)."""
    cx0, cy0, cx1, cy1 = container
    x0, y0, x1, y1 = item
    if orientation == "landscapeLeft":
        return (y0 - cy0, cx1 - x1, y1 - cy0, cx1 - x0, cy1 - cy0, cx1 - cx0)
    if orientation == "landscapeRight":
        return (cy1 - y1, x0 - cx0, cy1 - y0, x1 - cx0, cy1 - cy0, cx1 - cx0)
    if orientation == "portraitUpsideDown":
        return (cx1 - x1, cy1 - y1, cx1 - x0, cy1 - y0, cx1 - cx0, cy1 - cy0)
    return (x0 - cx0, y0 - cy0, x1 - cx0, y1 - cy0, cx1 - cx0, cy1 - cy0)


def edge_gap(u, edge):
    x0, y0, x1, y1, w, h = u
    return {"left": x0, "right": w - x1, "top": y0, "bottom": h - y1}[edge]


def select(patterns, found):
    """Ids matching the patterns, in order. A pattern ending in .* matches every id with that prefix."""
    out = []
    for p in patterns:
        out += [i for i in sorted(found) if fnmatch.fnmatchcase(i, p) and i not in out]
    return out


def screen_box(found):
    xs = [b[0] for b in found.values()] + [b[2] for b in found.values()]
    ys = [b[1] for b in found.values()] + [b[3] for b in found.values()]
    return (min(xs), min(ys), max(xs), max(ys)) if xs else (0, 0, 0, 0)


def merge(base, extra):
    """extra's rules added to base's: lists add up, if_present/if_absent merge per id, anything else: extra wins."""
    out = dict(base)
    for k, v in extra.items():
        if isinstance(v, list) and isinstance(out.get(k), list):
            out[k] = out[k] + v
        elif k in ("if_present", "if_absent") and isinstance(out.get(k), dict):
            both = dict(out[k])
            for i, sub in v.items():
                both[i] = merge(both.get(i, {}), sub)
            out[k] = both
        else:
            out[k] = v
    return out


def state_rules(rules, state, seen=()):
    """The state's rules with its extends sets pulled in (sets may extend other sets)."""
    r = rules["states"][state] if not seen else rules.get("sets", {}).get(state)
    if r is None:
        raise ValueError(f"no set '{state}'")
    out = {}
    for name in r.get("extends", []):
        if name in seen:
            raise ValueError(f"set '{name}' extends itself")
        out = merge(out, state_rules(rules, name, seen + (name,)))
    return merge(out, {k: v for k, v in r.items() if k != "extends"})


def with_conditions(r, found):
    """Fold if_present / if_absent into the rules, for the ids this dump has or lacks."""
    out = {k: v for k, v in r.items() if k not in ("if_present", "if_absent")}
    for key, want in (("if_present", True), ("if_absent", False)):
        for i, sub in r.get(key, {}).items():
            if bool(select([i], found)) == want:
                out = merge(out, with_conditions(sub, found))
    return out


def check(dump, rules, state, orientation="portrait"):
    """(problems, warnings) for one dump."""
    found = frames_by_id(dump)
    if state not in rules.get("states", {}):
        return [f"no rules for state '{state}'"], []
    try:
        r = with_conditions(state_rules(rules, state), found)
    except ValueError as e:
        return [str(e)], []
    cid = rules.get("container")
    if cid and cid not in found:
        return [f"container '{cid}' missing"], []
    container = found[cid] if cid else screen_box(found)
    U = {i: upright(b, container, orientation) for i, b in found.items()}
    problems, warnings = [], []
    for p in r.get("required", []):
        if isinstance(p, list):
            if not select(p, found):
                problems.append(f"none of {', '.join(p)} on screen")
        elif not select([p], found):
            problems.append(f"{p} missing")
    for i in select(r.get("hidden", []), found):
        problems.append(f"{i} should be hidden")
    for rule in r.get("flush", []):
        tol = rule.get("tol", 4)
        for i in select(rule["ids"], found):
            gap = edge_gap(U[i], rule["edge"])
            if abs(gap) > tol:
                problems.append(f"{i} is {gap:.0f}pt from the {rule['edge']} edge, expected flush (±{tol:g})")
    no = r.get("no_overlap")
    if no is not None:
        skip = set(select(no.get("except", []), found)) | ({cid} if cid else set())
        ids = [i for i in sorted(found) if i not in skip]
        tol = no.get("tol", 1)
        for a in range(len(ids)):
            for b in range(a + 1, len(ids)):
                p, q = found[ids[a]], found[ids[b]]
                dx, dy = min(p[2], q[2]) - max(p[0], q[0]), min(p[3], q[3]) - max(p[1], q[1])
                if dx > tol and dy > tol:
                    problems.append(f"{ids[a]} overlaps {ids[b]} by {dx:.0f}x{dy:.0f}pt")
    for rule in r.get("equal_inset", []):
        i, tol = rule["id"], rule.get("tol", 2)
        if i not in U:
            if not rule.get("optional"):
                problems.append(f"{i} missing")
            continue
        a, b = ("left", "right") if rule.get("axis", "x") == "x" else ("top", "bottom")
        ga, gb = edge_gap(U[i], a), edge_gap(U[i], b)
        if abs(ga - gb) > tol:
            problems.append(f"{i} inset {a} {ga:.0f}pt vs {b} {gb:.0f}pt, expected equal (±{tol:g})")
        elif "inset" in rule:
            want, itol = rule["inset"], rule.get("inset_tol", 4)
            if abs(ga - want) > itol or abs(gb - want) > itol:
                problems.append(f"{i} inset {ga:.0f}pt / {gb:.0f}pt, expected {want:g}pt each (±{itol:g})")
    for rule in r.get("gap", []):
        a, b = rule["above"], rule["below"]
        if a in U and b in U:
            if rule.get("top_half_only") and U[b][1] >= U[b][5] / 2:
                continue
            gap, want, tol = U[b][1] - U[a][3], rule.get("gap", 0), rule.get("tol", 4)
            if abs(gap - want) > tol:
                problems.append(f"{b} is {gap:.0f}pt under {a}, expected {want:g} (±{tol:g})")
    for rule in r.get("match", []):
        i, tol = rule["id"], rule.get("tol", 1)
        if i not in found:
            problems.append(f"{i} missing")
        elif max(abs(m - n) for m, n in zip(found[i], container)) > tol:
            problems.append(f"{i} does not match the container's frame (±{tol:g})")
    tap = r.get("min_tap")
    if tap:
        for i in select(tap.get("ids", []), found):
            x0, y0, x1, y1 = found[i]
            if min(x1 - x0, y1 - y0) < tap.get("size", 44):
                warnings.append(f"{i} is {x1 - x0:.0f}x{y1 - y0:.0f}pt, under the {tap.get('size', 44)}pt tap target")
    return problems, warnings


def fresh(dump, token):
    """True when the dump came from this launch (its token matches) and has frames."""
    return isinstance(dump, dict) and (token is None or dump.get("token") == token) and bool(frames_by_id(dump))


def stamp_problem(dump, state=None, text_size=None):
    """Why the dump isn't for this shot by its own stamps (state, textSize), or None. Unstamped dumps pass."""
    if state is not None and "state" in dump and dump["state"] != state:
        return f"layout dump is for state {dump['state']!r}, expected {state!r}"
    if text_size is not None and "textSize" in dump and dump["textSize"] != text_size:
        return f"layout dump is at text size {dump['textSize']!r}, expected {text_size!r}"
    return None


def probe(dump, rules, state, token, text_size=None):
    """True once the dump is this shot's: fresh, stamped right, the container drawn, and one settle_any id on screen."""
    if not fresh(dump, token) or stamp_problem(dump, state, text_size):
        return False
    found = frames_by_id(dump)
    cid = rules.get("container")
    if cid:
        b = found.get(cid)
        if b is None or b[2] - b[0] <= 1 or b[3] - b[1] <= 1:
            return False
    try:
        settle = state_rules(rules, state).get("settle_any", []) if state in rules.get("states", {}) else []
    except ValueError:
        return False
    return not settle or bool(select(settle, found))


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rules", required=True)
    ap.add_argument("--dump", required=True)
    ap.add_argument("--state", required=True)
    ap.add_argument("--orientation", default="portrait", choices=ORIENTATIONS)
    ap.add_argument("--token")
    ap.add_argument("--text-size")
    ap.add_argument("--where", default="")
    ap.add_argument("--probe", action="store_true")
    a = ap.parse_args(argv)
    where = a.where or a.state
    rules = json.load(open(a.rules, encoding="utf-8"))
    try:
        dump = json.load(open(a.dump, encoding="utf-8"))
    except (OSError, ValueError):
        dump = None
    if a.probe:
        return 0 if isinstance(dump, dict) and probe(dump, rules, a.state, a.token, a.text_size) else 1
    if dump is None:
        print(f"FAIL {where}: no layout dump"); return 1
    if not fresh(dump, a.token):
        print(f"FAIL {where}: stale or empty layout dump"); return 1
    stale = stamp_problem(dump, a.state, a.text_size)
    if stale:
        print(f"FAIL {where}: {stale}"); return 1
    problems, warnings = check(dump, rules, a.state, a.orientation)
    for w in warnings:
        print(f"WARN {where}: {w}")
    for p in problems:
        print(f"FAIL {where}: {p}")
    if not problems:
        print(f"PASS {where}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
