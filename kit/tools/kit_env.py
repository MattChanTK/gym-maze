"""Load the project's kit.env, and kit.<addon>.env for each add-on with a settings file, into os.environ when a kit
Python tool runs directly (python3 kit/tools/x.py), as lib.sh does for the bash tools. Values already in the
environment win. kit.<addon>.env is read after kit.env (so it wins over it) and only when kit/<addon>/ exists.
ADDONS lists add-ons with a settings file (same names as the loop in lib.sh); kit/ops/ has no kit.ops.env yet.
KIT_NO_ENV=1 turns it off."""
import os
import subprocess

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ADDONS = ("ios",)   # same list as lib.sh


def env_files(project_root):
    """kit.env, then kit.<addon>.env for each add-on that is installed and has the file. Only those that exist."""
    files = [os.path.join(project_root, "kit.env")]
    files += [os.path.join(project_root, "kit.%s.env" % addon) for addon in ADDONS
              if os.path.isdir(os.path.join(project_root, "kit", addon))]
    return [path for path in files if os.path.isfile(path)]


def load_kit_env(project_root=PROJECT_ROOT):
    files = env_files(project_root)
    if os.environ.get("KIT_NO_ENV") or not files:
        return
    # One bash reads every file in order, so $HOME, quotes and comments mean what they mean in lib.sh and a later file
    # overrides an earlier one before the environment is applied.
    dumped = subprocess.run(["bash", "-c", 'set -a; for f in "$@"; do source "$f"; done; env -0', "kit_env", *files],
                            cwd=project_root, capture_output=True, check=True).stdout
    for item in dumped.split(b"\0"):
        name, _, value = item.partition(b"=")
        if name.startswith(b"KIT_"):
            os.environ.setdefault(name.decode(), value.decode())
