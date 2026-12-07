#!/usr/bin/env python3
"""lane_shared.py and lane.py in the shared (several users) folder: planted links, FIFOs, foreign files."""
import json
import os
import pwd
import re
import subprocess
import sys
import tempfile


HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lane_shared as ls  # noqa: E402

count = failures = 0


def test(name, fn):
    global count, failures
    count += 1
    try:
        ok = fn()
    except Exception as exc:  # noqa: BLE001
        ok = False
        name += " (%s: %s)" % (type(exc).__name__, exc)
    if not ok:
        failures += 1
        print("FAIL " + name)


def raises(fn):
    try:
        fn()
    except OSError:
        return True
    return False


me = os.getuid()
other = me + 4242   # a uid that owns nothing here
with tempfile.TemporaryDirectory() as tmp:
    root = os.path.join(tmp, "kit-lanes")
    os.mkdir(root)
    os.chmod(root, 0o777)
    test("not sticky: not used", lambda: not ls.usable_shared(root))
    os.chmod(root, 0o1777)
    test("sticky, mine: used", lambda: ls.usable_shared(root))
    test("sticky but owned by someone else: not used", lambda: not ls.usable_shared(root, uid=other) or me == 0)
    link = os.path.join(tmp, "link-lanes")
    os.symlink(root, link)
    test("a link to the folder: not used", lambda: not ls.usable_shared(link))
    os.environ["KIT_SHARED_LANE_DIR"] = root
    test("default_lane_dir picks it", lambda: ls.default_lane_dir("/x") == (root, True))
    os.environ["KIT_SHARED_LANE_DIR"] = os.path.join(tmp, "missing")
    test("missing: per-user folder", lambda: ls.default_lane_dir("/x") == ("/x/kit-lanes", False))
    os.environ["KIT_SHARED_LANE_DIR"] = root

    # Lock files.
    secret = os.path.join(tmp, "precious.txt")
    with open(secret, "w") as fh:
        fh.write("keep me")
    os.symlink(secret, os.path.join(root, "heavy"))
    test("planted link as a lock: refused", lambda: raises(lambda: ls.open_lock(root, "heavy")))
    test("planted link: target untouched", lambda: open(secret).read() == "keep me")
    os.mkfifo(os.path.join(root, "light-0"))
    test("planted FIFO as a lock: refused, no hang", lambda: raises(lambda: ls.open_lock(root, "light-0")))
    fh = ls.open_lock(root, "light-1")
    test("new lock is a regular file, name is its path", lambda: fh.name == os.path.join(root, "light-1")
         and os.path.isfile(fh.name) and oct(os.stat(fh.name).st_mode & 0o777) == "0o644")
    fh.close()

    # Meta folders.
    test("my meta dir is made under u-<uid>", lambda: ls.my_meta_dir(root) == os.path.join(root, "u-%d" % me, "meta"))
    planted = os.path.join(tmp, "elsewhere")
    os.mkdir(planted)
    os.symlink(planted, os.path.join(root, "u-%d" % other))
    test("u-<uid> that is a link: skipped", lambda: all(uid != other for _, uid in ls.meta_dirs(root)))
    os.mkdir(os.path.join(root, "u-%d" % (other + 1)))
    os.mkdir(os.path.join(root, "u-%d" % (other + 1), "meta"))
    test("u-<uid> owned by another uid than its name: skipped",
         lambda: all(uid != other + 1 for _, uid in ls.meta_dirs(root)))

    mdir = ls.my_meta_dir(root)
    good = {"pid": os.getpid(), "lane": "light", "state": "running", "command": "x" * 900, "cwd": "/p",
            "branch": "b", "by": "terminal", "queued_at": 1.0, "started_at": 2.0, "log": "lane-1.log", "user": "root"}
    with open(os.path.join(mdir, "1.json"), "w") as f:
        json.dump(good, f)
    with open(os.path.join(mdir, "2.json"), "w") as f:
        json.dump({"pid": "1; rm -rf /", "lane": "light"}, f)
    with open(os.path.join(mdir, "3.json"), "w") as f:
        json.dump(dict(good, log="../../etc/passwd"), f)
    os.symlink(secret, os.path.join(mdir, "4.json"))
    recs = ls.all_meta(root)
    test("good meta read, command capped", lambda: any(r["command"] == "x" * 300 for r, _ in recs))
    test("bad pid type dropped", lambda: len(recs) == 2)
    test("log with a path: dropped to None", lambda: any(r["log"] is None for r, _ in recs))
    test("unknown keys (user) not kept", lambda: all("user" not in r for r, _ in recs))
    test("read_meta checks the owner", lambda: ls.read_meta(os.path.join(mdir, "1.json"), other) is None)
    test("clean_meta: wrong types dropped", lambda: ls.clean_meta({"pid": 1, "command": ["a"]}) is None
         and ls.clean_meta({"pid": True}) is None and ls.clean_meta({"pid": 1, "queued_at": "now"}) is None)

    # Another user's logs (the current user stands in for the runner user).
    name = pwd.getpwuid(me).pw_name
    logs = os.path.join(tmp, "kit-qa-logs")
    os.makedirs(os.path.join(logs, name))
    os.environ["KIT_SHARED_LOG_DIR"] = logs
    with open(os.path.join(logs, name, "lane-a.log"), "w") as f:
        f.write("hello")
    os.symlink(secret, os.path.join(logs, name, "lane-b.log"))
    test("user log read", lambda: ls.open_user_log(name, "lane-a.log").read() == b"hello")
    test("user log that is a link: refused", lambda: ls.open_user_log(name, "lane-b.log") is None)
    test("user log with a path: refused", lambda: ls.open_user_log(name, "../x") is None
         and ls.open_user_log("../" + name, "lane-a.log") is None)
    test("unknown user: refused", lambda: ls.open_user_log("no-such-user-kit", "lane-a.log") is None)
    for junk in (".hidden.log", "bad name.log"):
        with open(os.path.join(logs, name, junk), "w") as f:
            f.write("x")
    os.makedirs(os.path.join(logs, "no-such-user-kit"))
    with open(os.path.join(logs, "no-such-user-kit", "lane-c.log"), "w") as f:
        f.write("x")
    test("user logs listed as user/file; links, dot files, odd names, unknown users left out",
         lambda: [f["name"] for f in ls.list_user_logs()] == [name + "/lane-a.log"])
    test("user logs: skip_uid leaves that user out", lambda: ls.list_user_logs(skip_uid=me) == [])
    real = os.path.join(tmp, "real-logs")
    os.rename(os.path.join(logs, name), real)
    os.symlink(real, os.path.join(logs, name))
    test("user logs: a linked user folder is not listed", lambda: ls.list_user_logs() == [])
    os.unlink(os.path.join(logs, name))
    os.rename(real, os.path.join(logs, name))

    # lane.py end to end in the shared folder.
    os.unlink(os.path.join(root, "heavy"))
    os.unlink(os.path.join(root, "light-0"))
    env = dict(os.environ, KIT_QA_LOG_DIR=os.path.join(tmp, "own-logs"))
    for k in ("KIT_LANE_DIR", "KIT_LANE_RANK", "KIT_LANE_LOG"):
        env.pop(k, None)
    lane = os.path.join(HERE, "lane.sh")
    out = subprocess.run([lane, "light", "--", "bash", "-c", 'ls "$KIT_SHARED_LANE_DIR"/u-*/meta/; echo ran'],
                         env=env, capture_output=True, text=True, timeout=30)
    test("lane.py runs in the shared folder", lambda: out.returncode == 0 and "ran" in out.stdout)
    test("lane.py writes its status under u-<uid>/meta", lambda: re.search(r"^\d+\.json$", out.stdout, re.M) is not None)
    os.symlink(secret, os.path.join(root, "heavy"))
    bad = subprocess.run([lane, "heavy", "--", "true"], env=env, capture_output=True, text=True, timeout=30)
    test("lane.py refuses a planted heavy link", lambda: bad.returncode != 0 and open(secret).read() == "keep me")
    tok = "sk-ant-api03-" + "A" * 40
    out = subprocess.run([lane, "light", "--", "bash", "-c", 'cat "$KIT_SHARED_LANE_DIR"/u-*/meta/*.json', "x", tok],
                         env=env, capture_output=True, text=True, timeout=30)
    test("lane.py status never records a token", lambda: out.returncode == 0 and tok not in out.stdout)

print(f"{'PASS' if failures == 0 else 'FAIL'} {count} lane_shared tests" + (f" ({failures} failed)" if failures else ""))
raise SystemExit(1 if failures else 0)
