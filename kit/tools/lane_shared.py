#!/usr/bin/env python3
"""One run queue for every user of a Mac: /Users/Shared/kit-lanes (kit/ops/setup_mac_runner.sh --user makes it).

lane.py and kit/ops/qa_dashboard.py use it when KIT_LANE_DIR is unset and the folder exists, is a real
folder (not a link), is sticky (mode 1777, like /tmp) and belongs to root or to you. Otherwise they keep the
old per-user folder (${TMPDIR}/kit-lanes).

Layout of the shared folder. Another user (a CI runner user runs code from any branch) can write here, so:
  heavy, light-N, quick-N   lock files. Opened read-only with O_NOFOLLOW (flock needs no write access),
                            made with O_CREAT|O_EXCL. A planted link is refused; nothing is ever truncated.
  u-<uid>/meta/<pid>.json   status of that user's runs. Each user writes only under its own u-<uid>
                            (0755, owned by it). Readers check the folder and the file belong to that uid and
                            take the user name from the owner, never from the file.
Logs of another user: /Users/Shared/kit-qa-logs/<user>/ (the runner's KIT_QA_LOG_DIR), listed and read by the
dashboard only when the folder and the file are owned by that user and are not links.

Env (tests): KIT_SHARED_LANE_DIR, KIT_SHARED_LOG_DIR override the two /Users/Shared paths.
"""
import json
import os
import pwd
import re
import stat

USER_RE = re.compile(r"^[a-z_][a-z0-9_-]{0,31}$")
# Caps for fields read from another user's meta file.
TEXT_CAPS = {"command": 300, "cwd": 300, "branch": 200, "by": 200, "by_url": 300, "log": 120, "slot": 20,
             "lane": 10, "state": 10}
NUM_KEYS = ("queued_at", "started_at")
META_MAX_BYTES = 8192


def shared_root():
    return os.environ.get("KIT_SHARED_LANE_DIR", "/Users/Shared/kit-lanes")


def shared_logs_root():
    return os.environ.get("KIT_SHARED_LOG_DIR", "/Users/Shared/kit-qa-logs")


def usable_shared(path, uid=None):
    """True if path is a real, sticky folder owned by root or uid (default: you)."""
    uid = os.getuid() if uid is None else uid
    try:
        st = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISDIR(st.st_mode) and bool(st.st_mode & stat.S_ISVTX) and st.st_uid in (0, uid)


def default_lane_dir(tmpdir):
    """KIT_LANE_DIR unset: the shared folder when usable, else <tmpdir>/kit-lanes. (path, shared?)"""
    s = shared_root()
    if usable_shared(s):
        return s, True
    return os.path.join(tmpdir or "/tmp", "kit-lanes"), False


def _own_dir(path, uid):
    """mkdir path (0755) if missing; True if it is now a real folder owned by uid."""
    try:
        os.mkdir(path, 0o755)
    except FileExistsError:
        pass
    except OSError:
        return False
    try:
        st = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISDIR(st.st_mode) and st.st_uid == uid


def my_meta_dir(root):
    """u-<uid>/meta under the shared root, made and checked; None if someone else owns the name."""
    uid = os.getuid()
    u = os.path.join(root, "u-%d" % uid)
    m = os.path.join(u, "meta")
    if _own_dir(u, uid) and _own_dir(m, uid):
        return m
    return None


def open_lock(root, name):
    """Lock file in the shared root, read-only, never following a link. Made 0644 if missing."""
    path = os.path.join(root, name)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NONBLOCK", 0)   # NONBLOCK: a planted FIFO must not hang us
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0), 0o644)
        os.close(fd)
    except FileExistsError:
        pass
    fh = open(path, "r", opener=lambda p, _f: os.open(p, flags))   # .name stays the path
    if not stat.S_ISREG(os.fstat(fh.fileno()).st_mode):
        fh.close()
        raise OSError("lane lock %s is not a regular file" % path)
    return fh


def user_name(uid):
    try:
        return pwd.getpwuid(uid).pw_name
    except KeyError:
        return str(uid)


def meta_dirs(root):
    """[(meta dir, uid)] for every u-<uid> folder whose owner matches its name."""
    out = []
    try:
        names = sorted(os.listdir(root))
    except OSError:
        return out
    for n in names:
        m = re.fullmatch(r"u-(\d+)", n)
        if not m:
            continue
        uid = int(m.group(1))
        u, meta = os.path.join(root, n), os.path.join(root, n, "meta")
        try:
            su, sm = os.lstat(u), os.lstat(meta)
        except OSError:
            continue
        if stat.S_ISDIR(su.st_mode) and stat.S_ISDIR(sm.st_mode) and su.st_uid == uid and sm.st_uid == uid:
            out.append((meta, uid))
    return out


def clean_meta(rec):
    """Known keys with the right types and length caps; None if it doesn't look like lane meta."""
    if not isinstance(rec, dict):
        return None
    pid = rec.get("pid")
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return None
    out = {"pid": pid}
    for k, cap in TEXT_CAPS.items():
        v = rec.get(k)
        if v is None:
            out[k] = None
        elif isinstance(v, str):
            out[k] = v[:cap]
        else:
            return None
    for k in NUM_KEYS:
        v = rec.get(k)
        if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float))):
            return None
        out[k] = v
    out["quick"] = rec.get("quick") is True
    if out["log"] is not None and (out["log"] != os.path.basename(out["log"]) or out["log"].startswith(".")):
        out["log"] = None
    return out


def read_meta(path, uid):
    """Parsed, cleaned meta from a file owned by uid (no links, size-capped); None otherwise."""
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    except OSError:
        return None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_uid != uid or st.st_size > META_MAX_BYTES:
            return None
        with os.fdopen(fd, "rb") as fh:
            fd = None
            rec = json.loads(fh.read(META_MAX_BYTES).decode("utf-8", errors="replace"))
    except (OSError, ValueError):
        return None
    finally:
        if fd is not None:
            os.close(fd)
    return clean_meta(rec)


def all_meta(root):
    """[(cleaned meta, uid)] for every user's runs in the shared root."""
    out = []
    for mdir, uid in meta_dirs(root):
        try:
            names = sorted(f for f in os.listdir(mdir) if f.endswith(".json") and not f.startswith("."))
        except OSError:
            continue
        for n in names:
            rec = read_meta(os.path.join(mdir, n), uid)
            if rec is not None:
                out.append((rec, uid))
    return out


LOG_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def list_user_logs(skip_uid=None, limit=40):
    """[{name: "<user>/<file>", size, mtime}] newest first, for every user folder in the shared log root.
    A folder counts only when its name is a user that owns it; a file only when it is a regular file (not a
    link) owned by that user. skip_uid: leave out that user (the dashboard's own logs are in KIT_QA_LOG_DIR)."""
    root = shared_logs_root()
    try:
        users = sorted(os.listdir(root))
    except OSError:
        return []
    out = []
    for user in users:
        if not USER_RE.match(user):
            continue
        try:
            uid = pwd.getpwnam(user).pw_uid
        except KeyError:
            continue
        if uid == skip_uid:
            continue
        base = os.path.join(root, user)
        try:
            sb = os.lstat(base)
        except OSError:
            continue
        if not stat.S_ISDIR(sb.st_mode) or sb.st_uid != uid:
            continue
        try:
            entries = list(os.scandir(base))
        except OSError:
            continue
        for e in entries:
            if e.name.startswith(".") or not LOG_NAME_RE.match(e.name):
                continue
            try:
                st = e.stat(follow_symlinks=False)
            except OSError:
                continue
            if stat.S_ISREG(st.st_mode) and st.st_uid == uid:
                out.append({"name": user + "/" + e.name, "size": st.st_size, "mtime": st.st_mtime})
    out.sort(key=lambda f: f["mtime"], reverse=True)
    return out[:limit]


def open_user_log(user, name):
    """Read-only file object for another user's log, or None. Folder and file must be owned by that user,
    be no links, and stay under the shared log root."""
    if not USER_RE.match(user or "") or not name or name != os.path.basename(name) or name.startswith("."):
        return None
    try:
        uid = pwd.getpwnam(user).pw_uid
    except KeyError:
        return None
    base = os.path.join(shared_logs_root(), user)
    try:
        sb = os.lstat(base)
    except OSError:
        return None
    if not stat.S_ISDIR(sb.st_mode) or sb.st_uid != uid:
        return None
    path = os.path.join(base, name)
    real_root = os.path.realpath(shared_logs_root())
    if not os.path.realpath(path).startswith(os.path.join(real_root, user) + os.sep):
        return None
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    except OSError:
        return None
    st = os.fstat(fd)
    if not stat.S_ISREG(st.st_mode) or st.st_uid != uid:
        os.close(fd)
        return None
    return os.fdopen(fd, "rb")
