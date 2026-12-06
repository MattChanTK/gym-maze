#!/usr/bin/env python3
"""Hold a heavy (1), light (N) or quick (Q) run-queue slot, then run the command.

quick: few-second jobs (CI gates, status checks). They show in the light lane but have their own
slots, so a long light run never blocks them. First come, first served among quick jobs. A quick
run over KIT_LANE_QUICK_MAX_S is stopped (its whole process group) and exits 124.

The slot is fcntl.flock on an open file, so the kernel drops it when this
process exits, crashes, or is kill -9'd. No pid files.

Env:
  KIT_LANE_DIR          lock directory (default: /Users/Shared/kit-lanes when set up for several users,
                        see kit/tools/lane_shared.py; else ${TMPDIR}/kit-lanes)
  KIT_LANE_LIGHT_SLOTS  light slot count (default 3)
  KIT_LANE_QUICK_SLOTS  quick slot count (default 10)
  KIT_LANE_QUICK_MAX_S  quick run time cap in seconds (default 30)
  KIT_LANE_RANK         inherited rank: 1=light, 2=heavy
  KIT_LANE_LOG          log file this run already writes to (qa.sh sets it); recorded, not copied again
  KIT_QA_LOG_DIR        where a run without KIT_LANE_LOG writes lane-<time>-<pid>-<command>.log (default ~/qa-logs)
  KIT_LANE_LOG_KEEP     how many lane-*.log files to keep there (default 50)

Output: a run's stdout and stderr still go to the caller, and are also copied to its log so the QA
dashboard can show it. The command sees pipes, not a terminal (no colour). If the log can't be
made, the run goes on without one.

Best-effort status for kit/ops/qa_dashboard.py: <lock dir>/meta/<pid>.json while
waiting or holding, removed at exit. Errors never touch the lock; a kill -9
leaves a stale file that the dashboard drops (dead pid).
"""
import atexit
import fcntl
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time

sys.dont_write_bytecode = True   # no __pycache__ in the repo that vendors kit/ (qa.sh release needs a clean tree)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lane_shared  # noqa: E402

RANKS = {"quick": 1, "light": 1, "heavy": 2}
WAIT_NOTICE_S = 5
LIGHT_POLL_S = 0.2


def die(msg, code=2):
    print(f"lane.sh: {msg}", file=sys.stderr)
    raise SystemExit(code)


def held_rank():
    raw = os.environ.get("KIT_LANE_RANK", "0")
    try:
        return int(raw)
    except ValueError:
        return 0


_DIR = []


def lock_dir_info():
    """(path, shared?) once per run. KIT_LANE_DIR wins; then the shared folder; then ${TMPDIR}/kit-lanes."""
    if not _DIR:
        path = os.environ.get("KIT_LANE_DIR")
        shared = False
        if not path:
            path, shared = lane_shared.default_lane_dir(os.environ.get("TMPDIR", "/tmp"))
        if not shared:
            os.makedirs(path, exist_ok=True)
        _DIR.append((path, shared))
    return _DIR[0]


def lock_dir():
    return lock_dir_info()[0]


def open_slot(name):
    d, shared = lock_dir_info()
    if shared:
        return lane_shared.open_lock(d, name)
    return open(os.path.join(d, name), "a+")


def meta_dir():
    d, shared = lock_dir_info()
    if shared:
        return lane_shared.my_meta_dir(d)
    m = os.path.join(d, "meta")
    os.makedirs(m, exist_ok=True)
    return m


def safe_command(cmd):
    """The command line for status files, scrubbed of secrets and capped (other users may read it)."""
    text = " ".join(cmd)
    try:
        import scrub_report
        text = scrub_report.scrub(text, [])
    except Exception:
        pass
    return text[:300]


def positive_int(name, default):
    raw = os.environ.get(name, default)
    try:
        n = int(raw)
    except ValueError:
        die("%s must be a positive integer" % name)
    if n < 1:
        die("%s must be a positive integer" % name)
    return n


def light_slots():
    return positive_int("KIT_LANE_LIGHT_SLOTS", "3")


def quick_slots():
    return positive_int("KIT_LANE_QUICK_SLOTS", "10")


def quick_max_s():
    return positive_int("KIT_LANE_QUICK_MAX_S", "30")


META = {"pid": os.getpid(), "queued_at": time.time(), "started_at": None, "slot": None}


def started_by(env):
    """Who started this run, for the QA dashboard: KIT_LANE_OWNER if set, a GitHub Actions job (repo, PR or
    branch, workflow / job, run link), a Claude Code session (short id), or a terminal."""
    owner = env.get("KIT_LANE_OWNER")
    if owner:
        return {"by": owner, "by_url": None}
    if env.get("GITHUB_ACTIONS") == "true":
        repo = env.get("GITHUB_REPOSITORY", "")
        ref = env.get("GITHUB_REF", "")
        pr = re.match(r"refs/pull/(\d+)/", ref)
        where = "PR #" + pr.group(1) if pr else (env.get("GITHUB_REF_NAME") or ref or "?")
        url = None
        if repo and env.get("GITHUB_RUN_ID"):
            url = "%s/%s/actions/runs/%s" % (env.get("GITHUB_SERVER_URL", "https://github.com"), repo, env["GITHUB_RUN_ID"])
        return {"by": "GitHub %s %s · %s / %s" % (repo.split("/")[-1], where, env.get("GITHUB_WORKFLOW", "?"),
                                                  env.get("GITHUB_JOB", "?")), "by_url": url}
    if env.get("CLAUDECODE"):
        sid = (env.get("CLAUDE_CODE_SESSION_ID") or "")[:8]
        return {"by": "Claude session" + (" " + sid if sid else ""), "by_url": None}
    return {"by": "terminal", "by_url": None}


def write_meta(**fields):
    META.update(fields)
    try:
        d = meta_dir()
        if d is None:
            return
        path, tmp = os.path.join(d, "%d.json" % os.getpid()), os.path.join(d, ".%d.tmp" % os.getpid())
        if "branch" not in META:
            META["branch"] = None
            atexit.register(clear_meta, path)
            try:
                git = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], capture_output=True, text=True, timeout=2)
                META["branch"] = git.stdout.strip() if git.returncode == 0 else None
            except (OSError, subprocess.SubprocessError):
                pass
        with open(tmp, "w") as fh:
            json.dump(META, fh)
        os.replace(tmp, path)
    except Exception:
        pass


def clear_meta(path):
    try:
        os.unlink(path)
    except OSError:
        pass


def announce_while_waiting(name, stop):
    print(f"waiting for {name} lane", file=sys.stderr, flush=True)
    while not stop.wait(WAIT_NOTICE_S):
        print(f"waiting for {name} lane", file=sys.stderr, flush=True)


def try_lock(fh):
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except (BlockingIOError, OSError):
        return False


def log_dir(env):
    return env.get("KIT_QA_LOG_DIR") or os.path.expanduser("~/qa-logs")


def keep_count(env):
    try:
        return max(1, int(env.get("KIT_LANE_LOG_KEEP", "50")))
    except ValueError:
        return 50


def prune_logs(d, keep):
    try:
        logs = sorted((e for e in os.scandir(d) if e.is_file() and e.name.startswith("lane-") and e.name.endswith(".log")),
                      key=lambda e: e.stat().st_mtime, reverse=True)
        for e in logs[keep:]:
            os.unlink(e.path)
    except OSError:
        pass


def open_log(cmd, env, now=None):
    """(path, file) for a new lane-*.log in the log dir, or (None, None)."""
    try:
        d = log_dir(env)
        os.makedirs(d, exist_ok=True)
        slug = re.sub(r"[^A-Za-z0-9._-]", "_", os.path.basename(cmd[0]))[:40] or "run"
        name = "lane-%s-%d-%s.log" % (time.strftime("%Y%m%d-%H%M%S", time.localtime(now)), os.getpid(), slug)
        path = os.path.join(d, name)
        fh = open(path, "ab", buffering=0)
        prune_logs(d, keep_count(env))
        return path, fh
    except OSError:
        return None, None


def pump(src, dst, log, lock):
    """Copy a child's pipe to our stream and the log until EOF. Log errors stop logging, not output."""
    while True:
        try:
            chunk = os.read(src.fileno(), 65536)
        except OSError:
            break
        if not chunk:
            break
        try:
            dst.write(chunk)
            dst.flush()
        except OSError:
            pass
        if log is not None:
            with lock:
                try:
                    log.write(chunk)
                except OSError:
                    pass


def stop_group(proc, log):
    """Over the quick cap: TERM the child's process group, KILL it 2 s later. Returns 124 (like timeout)."""
    msg = "lane.sh: quick run went over %ds; stopped (use the light lane for longer jobs)\n" % quick_max_s()
    sys.stderr.write(msg)
    sys.stderr.flush()
    if log is not None:
        try:
            log.write(msg.encode())
        except OSError:
            pass
    for sig, grace in ((signal.SIGTERM, 2), (signal.SIGKILL, 5)):
        try:
            os.killpg(proc.pid, sig)
        except OSError:
            pass
        try:
            proc.wait(grace)
            break
        except subprocess.TimeoutExpired:
            continue
    return 124


def run_command(cmd, log=None, limit=None):
    # Keep the lock fd in this process (CLOEXEC, not inherited). A child like
    # sleep or xcodebuild then cannot pin the slot after this process is killed.
    # With a limit (quick), the child gets its own process group so the cap stops everything it started.
    group = limit is not None
    if log is None:
        proc = subprocess.Popen(cmd, start_new_session=group)
    else:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=group)
    def forward(signum, _frame):
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signum) if group else proc.send_signal(signum)
            except OSError:
                pass
    signal.signal(signal.SIGINT, forward)
    signal.signal(signal.SIGTERM, forward)
    pumps = []
    if log is not None:
        lock = threading.Lock()
        pumps = [threading.Thread(target=pump, args=(proc.stdout, sys.stdout.buffer, log, lock), daemon=True),
                 threading.Thread(target=pump, args=(proc.stderr, sys.stderr.buffer, log, lock), daemon=True)]
        for t in pumps:
            t.start()
    try:
        code = proc.wait(limit)
    except subprocess.TimeoutExpired:
        code = stop_group(proc, log)
    for t in pumps:
        t.join(5)
    raise SystemExit(code)


def acquire_heavy():
    fh = open_slot("heavy")
    if try_lock(fh):
        write_meta(state="running", slot="heavy", started_at=time.time())
        return [fh]
    write_meta(state="waiting")
    stop = threading.Event()
    threading.Thread(target=announce_while_waiting, args=("heavy", stop), daemon=True).start()
    fcntl.flock(fh, fcntl.LOCK_EX)
    stop.set()
    write_meta(state="running", slot="heavy", started_at=time.time())
    return [fh]


def acquire_light():
    n = light_slots()
    files = [open_slot("light-%d" % i) for i in range(n)]

    def any_slot():
        for fh in files:
            if try_lock(fh):
                return fh
        return None

    got = any_slot()
    if got is None:
        write_meta(state="waiting")
        stop = threading.Event()
        threading.Thread(target=announce_while_waiting, args=("light", stop), daemon=True).start()
        while True:
            time.sleep(LIGHT_POLL_S)
            got = any_slot()
            if got is not None:
                stop.set()
                break
    write_meta(state="running", slot=os.path.basename(got.name), started_at=time.time())
    for fh in files:
        if fh is not got:
            fh.close()
    return [got]


def quick_records(d):
    """Status records to compare against: every user's in the shared folder, else this folder's meta/."""
    if lock_dir_info()[1]:
        return [rec for rec, _ in lane_shared.all_meta(d)]
    recs = []
    try:
        names = os.listdir(os.path.join(d, "meta"))
    except OSError:
        return recs
    for name in names:
        if not name.endswith(".json") or name.startswith("."):
            continue
        try:
            with open(os.path.join(d, "meta", name)) as fh:
                recs.append(json.load(fh))
        except (OSError, ValueError):
            continue
    return recs


def older_quick_waiter(d, me, mine):
    """True if a live quick run queued before us (queued_at, pid) is still waiting: first come, first served."""
    for rec in quick_records(d):
        try:
            pid, queued = int(rec.get("pid")), float(rec.get("queued_at"))
        except (ValueError, TypeError, AttributeError):
            continue
        if pid == me or not rec.get("quick") or rec.get("state") != "waiting" or (queued, pid) >= (mine, me):
            continue
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            continue
        except OSError:
            pass
        return True
    return False


def acquire_quick():
    d = lock_dir()
    files = [open_slot("quick-%d" % i) for i in range(quick_slots())]

    def any_slot():
        for fh in files:
            if try_lock(fh):
                return fh
        return None

    got = any_slot()
    if got is None:
        write_meta(state="waiting")
        stop = threading.Event()
        threading.Thread(target=announce_while_waiting, args=("quick", stop), daemon=True).start()
        while got is None:
            time.sleep(LIGHT_POLL_S)
            if not older_quick_waiter(d, META["pid"], META["queued_at"]):
                got = any_slot()
        stop.set()
    write_meta(state="running", slot=os.path.basename(got.name), started_at=time.time())
    for fh in files:
        if fh is not got:
            fh.close()
    return [got]


def parse_args(argv):
    usage = "usage: tools/lane.sh heavy|light|quick [--] command [args…]"
    if not argv or argv[0] in ("-h", "--help"):
        die(usage)
    kind = argv[0]
    if kind not in RANKS:
        die(usage)
    rest = argv[1:]
    if rest and rest[0] == "--":
        rest = rest[1:]
    if not rest:
        die(usage)
    return kind, rest


def main(argv):
    kind, cmd = parse_args(argv)
    rank = RANKS[kind]
    have = held_rank()
    try:
        if have < rank:
            META.update(lane="light" if kind == "quick" else kind, command=safe_command(cmd), cwd=os.getcwd(),
                        **started_by(os.environ))
            if kind == "quick":
                META["quick"] = True
            log = None
            if os.environ.get("KIT_LANE_LOG"):
                META["log"] = os.path.basename(os.environ["KIT_LANE_LOG"])
            else:
                path, log = open_log(cmd, os.environ)
                if path:
                    META["log"] = os.path.basename(path)
                    os.environ["KIT_LANE_LOG"] = path   # nested lane runs record it, don't copy again
            held = {"heavy": acquire_heavy, "light": acquire_light, "quick": acquire_quick}[kind]()
            globals()["_LANE_FILES"] = held
            os.environ["KIT_LANE_RANK"] = str(rank)
            run_command(cmd, log, quick_max_s() if kind == "quick" else None)
        else:
            os.execvp(cmd[0], cmd)
    except OSError as exc:
        die("could not exec %s: %s" % (cmd[0], exc), 127)


if __name__ == "__main__":
    main(sys.argv[1:])
