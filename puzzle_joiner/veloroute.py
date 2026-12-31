"""Handing a georeferenced export straight to veloroute.

veloroute imports a map overlay with `mix velo.map.image.from_qgis <project>
<article>`, which reads the QGIS project, converts the rasters it lists into
PMTiles, and records the article's ground footprint in `map.osm`. All of that
is what `export.export_geotiff` and `export.write_qgis_project` already write,
so the only thing left is to run the task on them.

Running it from here rather than by hand is mostly about the first argument:
the task wants the `.qgs` project and the obvious file to reach for is the
`.tif` beside it, which fails deep inside an XML parser. The path is filled in
from the export that just wrote it, so it cannot be the wrong one.

The task shells out to docker and takes minutes, so it belongs on the export
worker, after the files are on disk, with its output streamed back rather than
held until the end.
"""

import os
import shutil
import subprocess
import threading

# Where the veloroute checkout lives. The task is a mix task, so it has to run
# from the project root; nothing about it can be done from outside.
REPO_DIR = os.path.expanduser("~/code/veloroutev2")

TASK = "velo.map.image.from_qgis"

# The conversion builds a docker image and renders every zoom level.
TIMEOUT = 60 * 60

# Absolute, because this runs out of a GUI process whose PATH is whatever
# launched it, and the shims directory on that PATH is not the binary.
MISE = "/usr/local/bin/mise"

# How long a cancelled task gets to stop its container before it is killed.
CANCEL_GRACE = 30


def available(repo_dir: str = REPO_DIR) -> bool:
    """Whether the veloroute checkout is where it is expected to be."""
    return os.path.isfile(os.path.join(repo_dir, "mix.exs"))


def _command(project_path: str, article: str) -> list:
    """The task's command line, through mise when it is installed.

    The repo pins its own Elixir, OTP and Rust in `.tool-versions`, and this
    process inherits whatever versions launched the app — here, two minor
    versions behind. That is not a detail: mix throws away `_build` when the
    compiler version changes, so an import run on the wrong Elixir forces a
    full recompile, and the next run of the dev server forces another one back.
    `mise exec` resolves the repo's own versions, which also gets the native
    deps a working cargo instead of a stale shim.
    """
    task = ["mix", TASK, project_path, article]
    if os.path.isfile(MISE):
        return [MISE, "exec", "--", *task]
    return task


def dev_server_running(repo_dir: str = REPO_DIR) -> bool:
    """Whether some other BEAM process is already working in the checkout.

    Two mix processes on one `_build` corrupt each other's artifacts, so this
    is worth asking before starting rather than finding out afterwards. Best
    effort by its nature: a dev server started from somewhere else, or inside a
    container, looks like nothing at all from here.
    """
    try:
        entries = os.listdir("/proc")
    except OSError:
        return False
    target = os.path.realpath(repo_dir)
    for name in entries:
        if not name.isdigit():
            continue
        try:
            if os.path.realpath(f"/proc/{name}/cwd") != target:
                continue
            exe = os.path.realpath(f"/proc/{name}/exe")
        except OSError:
            continue        # gone, or another user's
        if "beam.smp" in exe or "/erts-" in exe:
            return True
    return False


def run_import(project_path: str, article: str, repo_dir: str = REPO_DIR,
               timeout: int = TIMEOUT, overwrite: bool = False,
               on_line=None, cancel=None) -> tuple:
    """Run the import task on `project_path`. Returns (ok, output).

    `article` is whatever the task accepts to name an article — its name, or
    the path of its `.ex` file. `on_line` is called with each line as it
    arrives, which is the only sign of life during a conversion that takes
    minutes; the lines are collected as well, for reporting a failure.

    The task is interactive: it asks before replacing an existing `.pmtiles`
    for that article, and nobody can see the prompt from here. So the answer is
    decided in advance by `overwrite` and piped in. Closing stdin instead would
    not do — the task reads EOF as the prompt's default, and that default is
    yes, so a closed stdin quietly overwrites. One line is enough because the
    task asks exactly once.

    Answering no makes it stop with "not overwriting existing files", which
    comes back as a failure with that text, which is the truth of it.

    Setting the `cancel` event stops the task with SIGTERM. The task traps it
    and runs `docker kill` on its container. A SIGKILL would leave the
    container running. If the task has not stopped after `CANCEL_GRACE`
    seconds, it gets SIGKILL. A cancelled run comes back as a failure.
    """
    if not available(repo_dir):
        return False, f"no veloroute checkout at {repo_dir}"
    command = _command(project_path, article)
    if not shutil.which(command[0]) and not os.path.isfile(command[0]):
        return False, f"{command[0]} is not installed"
    try:
        proc = subprocess.Popen(
            command, cwd=repo_dir,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, bufsize=1,
        )
    except FileNotFoundError:
        return False, f"{command[0]} is not installed"

    # The read loop below blocks until the task closes its output, so the
    # timeout cannot be a parameter of it. A timer that kills the process is
    # what ends the loop.
    expired = threading.Event()

    def give_up():
        expired.set()
        proc.kill()

    timer = threading.Timer(timeout, give_up)
    timer.start()

    finished = threading.Event()
    cancelled = threading.Event()

    def watch_cancel():
        while not finished.is_set():
            if cancel.wait(0.2):
                cancelled.set()
                proc.terminate()
                try:
                    proc.wait(CANCEL_GRACE)
                except subprocess.TimeoutExpired:
                    proc.kill()
                return

    if cancel is not None:
        threading.Thread(target=watch_cancel, daemon=True).start()
    lines = []
    try:
        proc.stdin.write("y\n" if overwrite else "n\n")
        proc.stdin.flush()
        proc.stdin.close()
        for line in proc.stdout:
            line = line.rstrip("\n")
            lines.append(line)
            if on_line and line.strip():
                on_line(line)
        proc.wait()
    finally:
        finished.set()
        timer.cancel()
        proc.stdout.close()

    output = "\n".join(lines).strip()
    if cancelled.is_set():
        return False, f"{TASK} was cancelled"
    if expired.is_set():
        return False, f"{TASK} did not finish within {timeout // 60} minutes"
    # The task reports its own failures on stdout and still exits 0, so the
    # exit status alone would call a failed conversion a success.
    ok = proc.returncode == 0 and "failed to convert" not in output
    return ok, output
