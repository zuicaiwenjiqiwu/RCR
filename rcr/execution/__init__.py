from contextlib import contextmanager
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]

class SetupError(ValueError):
    pass


def executable(env, fallback):
    cmd = shutil.which(os.getenv(env, fallback))
    if not cmd:
        raise SetupError(f"Set {env} to a working {fallback} executable")
    return str(Path(cmd).resolve())


@contextmanager
def output_lock(folder):
    if ROOT / "output" not in folder.parents:
        raise SetupError("Choose a subdirectory under output/")
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".lock").open("a+b") as fd:
        try:
            if os.name == "nt":
                import msvcrt
                fd.seek(0)
                msvcrt.locking(fd.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (BlockingIOError, PermissionError, OSError) as err:
            print(f"Another process has the render directory open: {folder}: {err}", file=sys.stderr)
            raise SystemExit(75) from err
        yield
