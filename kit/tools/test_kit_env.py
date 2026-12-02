"""Tests for kit/tools/kit_env.py and lib.sh: kit.env is read by bash, only KIT_* names are taken, the environment wins,
KIT_NO_ENV turns it off, and kit.<addon>.env is read after kit.env only when kit/<addon>/ is installed."""
import os
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kit_env  # noqa: E402
from kit_env import load_kit_env  # noqa: E402

failures, count = 0, 0


def check(name, got, want):
    global failures, count
    count += 1
    if got != want:
        failures += 1
        print("FAIL %s: got %r want %r" % (name, got, want))


for name in ("KIT_NO_ENV", "KIT_FROM_FILE", "KIT_ALREADY_SET", "NOT_A_KIT_NAME"):
    os.environ.pop(name, None)
with tempfile.TemporaryDirectory() as project:
    with open(os.path.join(project, "kit.env"), "w") as f:
        f.write('# comment\nKIT_FROM_FILE="$HOME/x y"\nKIT_ALREADY_SET="file"\nNOT_A_KIT_NAME="no"\n')
    os.environ["KIT_NO_ENV"] = "1"
    load_kit_env(project)
    check("KIT_NO_ENV skips", os.environ.get("KIT_FROM_FILE"), None)
    del os.environ["KIT_NO_ENV"]
    os.environ["KIT_ALREADY_SET"] = "env"
    load_kit_env(project)
    check("expands like bash", os.environ.get("KIT_FROM_FILE"), os.path.expanduser("~") + "/x y")
    check("environment wins", os.environ.get("KIT_ALREADY_SET"), "env")
    check("only KIT_ names", os.environ.get("NOT_A_KIT_NAME"), None)
with tempfile.TemporaryDirectory() as empty:
    load_kit_env(empty)
    check("no kit.env is fine", True, True)


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)


ADDON_NAMES = ("KIT_BOTH", "KIT_ONLY_BASE", "KIT_ONLY_IOS", "KIT_ENV_WINS")
BASE = 'KIT_BOTH="base"\nKIT_ONLY_BASE="base-only"\nKIT_ENV_WINS="base"\n'
IOS = '# KIT_COMMENTED="no"\nKIT_BOTH="ios"\nKIT_ONLY_IOS="ios-only"\nKIT_ENV_WINS="ios"\n'


def load_in(project, keep=()):
    for name in ADDON_NAMES:
        if name not in keep:
            os.environ.pop(name, None)
    load_kit_env(project)
    return {name: os.environ.get(name) for name in ADDON_NAMES}


with tempfile.TemporaryDirectory() as project:
    write(os.path.join(project, "kit.env"), BASE)
    write(os.path.join(project, "kit.ios.env"), IOS)
    got = load_in(project)
    check("add-on not installed: kit.ios.env ignored", got["KIT_ONLY_IOS"], None)
    check("add-on not installed: kit.env still read", got["KIT_BOTH"], "base")
    os.makedirs(os.path.join(project, "kit", "ios"))
    got = load_in(project)
    check("add-on installed: its file is read", got["KIT_ONLY_IOS"], "ios-only")
    check("add-on installed: wins over kit.env", got["KIT_BOTH"], "ios")
    check("add-on installed: key only in kit.env still works", got["KIT_ONLY_BASE"], "base-only")
    os.environ["KIT_ENV_WINS"] = "env"
    check("add-on installed: environment wins", load_in(project, keep=("KIT_ENV_WINS",))["KIT_ENV_WINS"], "env")
    os.environ["KIT_NO_ENV"] = "1"
    check("add-on installed: KIT_NO_ENV skips", load_in(project)["KIT_ONLY_IOS"], None)
    del os.environ["KIT_NO_ENV"]
    os.remove(os.path.join(project, "kit.ios.env"))
    check("add-on installed, no file: fine", load_in(project)["KIT_BOTH"], "base")
    os.remove(os.path.join(project, "kit.env"))
    write(os.path.join(project, "kit.ios.env"), IOS)
    check("add-on file alone is read", load_in(project)["KIT_ONLY_IOS"], "ios-only")
for name in ADDON_NAMES:
    os.environ.pop(name, None)

# lib.sh (what the bash tools source) must agree with kit_env.py.
lib = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib.sh")
with tempfile.TemporaryDirectory() as project:
    subprocess.run(["git", "init", "-q", project], check=True)
    os.makedirs(os.path.join(project, "kit", "tools"))
    shutil.copy(lib, os.path.join(project, "kit", "tools", "lib.sh"))
    write(os.path.join(project, "kit.env"), BASE)
    write(os.path.join(project, "kit.ios.env"), IOS)
    write(os.path.join(project, ".env.local"), 'KIT_LATE="local"\n')
    all_names = ADDON_NAMES + ("KIT_LATE",)
    echo = "echo " + " ".join("${%s:-unset}" % n for n in all_names)

    def sourced(extra=None):
        env = {k: v for k, v in os.environ.items() if not k.startswith("KIT_")}
        env.update(extra or {})
        out = subprocess.run(["bash", "-c", "source kit/tools/lib.sh; " + echo], cwd=project, env=env,
                             capture_output=True, text=True, check=True).stdout.split()
        return dict(zip(all_names, out))

    got = sourced()
    check("lib.sh, add-on not installed: kit.ios.env ignored", got["KIT_ONLY_IOS"], "unset")
    check("lib.sh, add-on not installed: kit.env read", got["KIT_BOTH"], "base")
    os.makedirs(os.path.join(project, "kit", "ios"))
    got = sourced()
    check("lib.sh, add-on installed: its file read and wins over kit.env", (got["KIT_BOTH"], got["KIT_ONLY_IOS"]), ("ios", "ios-only"))
    check("lib.sh, add-on installed: key only in kit.env works", got["KIT_ONLY_BASE"], "base-only")
    check("lib.sh: .env.local still read last", got["KIT_LATE"], "local")
    check("lib.sh, KIT_NO_ENV skips both", sourced({"KIT_NO_ENV": "1"})["KIT_ONLY_IOS"], "unset")

def lib_sh_addons():
    import re
    text = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib.sh")).read()
    match = re.search(r"for addon in ([^;]+);", text)
    return tuple(match.group(1).split()) if match else ()


check("kit_env.ADDONS matches lib.sh loop", kit_env.ADDONS, lib_sh_addons())

print("FAIL %d of %d kit_env checks" % (failures, count) if failures else "PASS %d kit_env checks" % count)
sys.exit(1 if failures else 0)
