#!/usr/bin/python3
"""Local FIFO experiment queue. The worker runs as a systemd user service."""

import argparse
import curses
import json
import os
from pathlib import Path
import re
import shlex
import sqlite3
import subprocess
import sys
import textwrap
import time
import tomllib


STATE = Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local/state")) / "schedule"
CONFIG = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "schedule/config.toml"
SCRIPT = Path(__file__).resolve()
POLL_SECONDS = 3


def connect():
    STATE.mkdir(mode=0o700, parents=True, exist_ok=True)
    db = sqlite3.connect(STATE / "queue.db", isolation_level=None)
    db.row_factory = sqlite3.Row
    db.execute("""CREATE TABLE IF NOT EXISTS jobs (
        id INTEGER PRIMARY KEY AUTOINCREMENT, cwd TEXT, argv TEXT, env TEXT,
        pool TEXT, count INTEGER, state TEXT DEFAULT 'queued', gpus TEXT, screen TEXT
    )""")
    return db


def smi(query):
    output = subprocess.check_output(
        ["nvidia-smi", f"--query-{query}", "--format=csv,noheader,nounits"],
        text=True, timeout=15, stderr=subprocess.STDOUT,
    )
    return [s.strip() for s in output.splitlines() if s.strip()]


def inventory():
    cards = {}
    for row in smi("gpu=index,uuid"):
        index, uuid = (s.strip() for s in row.split(","))
        cards[index] = uuid
    if not cards:
        raise ValueError("No NVIDIA GPUs found")
    return cards


def configured_pool():
    path = CONFIG if CONFIG.exists() else SCRIPT.with_name("config.example.toml")
    with path.open("rb") as f:
        gpus = tomllib.load(f).get("gpus")
    if gpus == "all":
        return "all"
    if not isinstance(gpus, list) or not gpus or any(type(i) is not int or i < 0 for i in gpus):
        raise ValueError(f'{path} needs a GPU list like gpus = [0, 1] or gpus = "all"')
    return ",".join(map(str, gpus))


def eligible(pool, cards):
    if pool == "all":
        return list(cards)
    indices = [i.strip() for i in pool.split(",")]
    if len(set(indices)) != len(indices) or not set(indices) <= cards.keys():
        raise ValueError(f"Expected distinct GPU indices from {','.join(cards)}")
    return indices


def submit(db, args):
    pool = args.gpus if args.gpus is not None else configured_pool()
    choices = eligible(pool, inventory())
    if not 1 <= args.count <= len(choices):
        raise ValueError(f"Invalid GPU count {args.count}. Pool {pool} has {len(choices)} GPUs.")
    # Preserve the submitter's Python environment without saving the whole shell environment.
    keys = ("PATH", "PYTHONPATH", "VIRTUAL_ENV", "LD_LIBRARY_PATH")
    env = {k: os.environ[k] for k in keys if k in os.environ}
    job = db.execute(
        "INSERT INTO jobs(cwd, argv, env, pool, count) VALUES (?, ?, ?, ?, ?)",
        (os.getcwd(), json.dumps(args.command), json.dumps(env), ",".join(choices), args.count),
    ).lastrowid
    unit = "GPU" if args.count == 1 else "GPUs"
    print(f"Queued #{job} for {args.count} {unit} from {','.join(choices)}")


def remove(db, job):
    if not db.execute("DELETE FROM jobs WHERE id=? AND state='queued'", (job,)).rowcount:
        raise ValueError(f"#{job} is no longer queued")
    return f"Removed #{job}"


def finish(db, job, state):
    db.execute("UPDATE jobs SET state=? WHERE id=? AND state='running'", (state, job))


def run(db, job):
    """Inside the experiment's Screen window."""
    row = db.execute("SELECT * FROM jobs WHERE id=? AND state='running'", (job,)).fetchone()
    if not row:
        return
    try:
        env = os.environ | json.loads(row["env"])
        env.update(PWD=row["cwd"], CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=row["gpus"])
        code = subprocess.run(json.loads(row["argv"]), cwd=row["cwd"], env=env).returncode
        state = "done" if code == 0 else f"exit {code}"
    except OSError as exc:
        print(exc, file=sys.stderr)
        state = "failed"
    except KeyboardInterrupt:
        state = "stopped"
    finish(db, job, state)


def launch(db, job, indices):
    name = f"exp-{job}-" + time.strftime("%Y%m%d-%H%M")
    # Claim the row before launch. A simultaneous removal can only win while queued.
    claimed = db.execute(
        "UPDATE jobs SET state='running', screen=?, gpus=? WHERE id=? AND state='queued'",
        (name, ",".join(indices), job),
    )
    if not claimed.rowcount:
        return
    try:
        # A separate scope keeps the experiment alive across worker restarts.
        subprocess.run([
            "systemd-run", "--user", "--scope", "--quiet",
            "screen", "-c", "/dev/null", "-L", "-Logfile", str(STATE / f"{job}.log"),
            "-dmS", name, sys.executable, str(SCRIPT), "_run", str(job),
        ], check=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        finish(db, job, "failed")
        raise


def reserved_gpus(db):
    running = db.execute("SELECT * FROM jobs WHERE state='running'").fetchall()
    if not running:
        return set()

    # Recover from a killed screen or reboot, where run() can't report an exit.
    result = subprocess.run(["screen", "-ls"], capture_output=True, text=True, timeout=10)
    if result.returncode and "No Sockets" not in result.stdout:
        raise RuntimeError(result.stderr or result.stdout or "screen -ls failed")
    sessions = set()
    for line in result.stdout.splitlines():
        match = re.match(r"\s*\d+\.(\S+)", line)
        if match and "(Dead" not in line:
            sessions.add(match[1])
    reserved = set()
    for row in running:
        if row["screen"] in sessions:
            reserved.update(row["gpus"].split(","))
        else:
            finish(db, row["id"], "lost")
    return reserved


def dispatch(db):
    reserved = reserved_gpus(db)
    queue = db.execute("SELECT * FROM jobs WHERE state='queued' ORDER BY id").fetchall()
    if not queue:
        return
    cards = inventory()
    busy = set(smi("compute-apps=gpu_uuid"))
    busy.discard("No running processes found")
    if busy - set(cards.values()):
        raise ValueError("Unrecognized GPU in nvidia-smi process list. Waiting to retry.")
    reserved.update(i for i, uuid in cards.items() if uuid in busy)
    for row in queue:
        free = [i for i in eligible(row["pool"], cards) if i not in reserved]
        if len(free) < row["count"]:
            break  # Strict FIFO, including jobs waiting for several GPUs.
        chosen = free[:row["count"]]
        launch(db, row["id"], chosen)
        reserved.update(chosen)


def worker(db):
    error = STATE / "worker.error"
    while True:
        try:
            dispatch(db)
            error.unlink(missing_ok=True)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            message = str(exc)
            if not error.exists() or error.read_text() != message:
                print(message, file=sys.stderr, flush=True)
                error.write_text(message)
        time.sleep(POLL_SECONDS)


def jobs(db):
    return db.execute("""SELECT * FROM jobs WHERE state IN ('queued', 'running')
        OR id IN (SELECT id FROM jobs WHERE state NOT IN ('queued', 'running')
                  ORDER BY id DESC LIMIT 5)
        ORDER BY CASE WHEN state IN ('queued', 'running') THEN id END NULLS LAST, id DESC""").fetchall()


def line(row):
    gpus = row["gpus"] or f"{row['count']} of {row['pool']}"
    project = Path(row["cwd"]).name or "/"
    cmd = shlex.join(json.loads(row["argv"]))
    return f"{row['id']:4}  {row['state']:<9} {gpus:<13} {project:<14.14} {cmd}"


HEADER = "  ID  STATE     GPUS          DIRECTORY      COMMAND"


def status(db, window=None):
    index = 0
    selected = None
    message = ""
    if window:
        curses.curs_set(0)
        window.timeout(1000)
    while True:
        rows = jobs(db)
        try:
            warning = (STATE / "worker.error").read_text().strip()
        except FileNotFoundError:
            warning = ""
        if not window:
            if warning:
                print(warning, file=sys.stderr)
            print(HEADER)
            for row in rows:
                attach = f"  screen -r {row['screen']}" if row["state"] == "running" else ""
                print(f"{line(row)}  ({row['cwd']}){attach}")
            return

        height, width = window.getmaxyx()
        window.erase()

        def draw(y, text, style=0):
            if 0 <= y < height:
                window.addnstr(y, 0, text.replace("\n", " "), width - 1, style)

        draw(0, "schedule    ↑/↓ select    d delete queued    q quit", curses.A_BOLD)
        draw(1, HEADER, curses.A_UNDERLINE)
        # Follow the selected ID when another job completes and the list moves.
        index = next((i for i, r in enumerate(rows) if r["id"] == selected), index)
        index = max(0, min(index, len(rows) - 1))
        capacity = max(1, height - 8)
        start = max(0, index - capacity + 1)
        for i in range(start, min(len(rows), start + capacity)):
            draw(2 + i - start, line(rows[i]), curses.A_REVERSE if i == index else 0)
        if rows:
            row = rows[index]
            cmd = shlex.join(json.loads(row["argv"]))
            for i, part in enumerate(textwrap.wrap(cmd, max(10, width - 1), max_lines=3)):
                draw(height - 6 + i, part)
            draw(height - 3, row["cwd"])
            if row["screen"]:
                attach = f"screen -r {row['screen']}    " if row["state"] == "running" else ""
                draw(height - 2, attach + str(STATE / f"{row['id']}.log"))
        else:
            draw(2, "No experiments yet.")
        draw(height - 1, message or warning, curses.A_BOLD)
        key = window.getch()
        if key in (ord("q"), 27):
            return
        if not rows:
            continue
        if key in (curses.KEY_DOWN, ord("j")):
            index = min(len(rows) - 1, index + 1)
        if key in (curses.KEY_UP, ord("k")):
            index = max(0, index - 1)
        selected = rows[index]["id"]
        message = ""
        if key in (ord("d"), curses.KEY_DC):
            try:
                message = remove(db, selected)
            except ValueError as exc:
                message = str(exc)


def main():
    parser = argparse.ArgumentParser(
        description="Queue a GPU experiment. With no command, open the live queue.",
        epilog="schedule status | schedule list (snapshot) | schedule rm ID",
    )
    parser.add_argument("-g", "--gpu-count", dest="count", type=int, default=1,
                        help="number of GPUs to reserve together (default 1)")
    parser.add_argument("--gpus", default=os.getenv("SCHEDULE_GPUS"),
                        help="nvidia-smi indices like 1,3 or all. Overrides SCHEDULE_GPUS and config.toml")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    db = connect()
    match args.command:
        case ["_worker"]:
            worker(db)
        case ["_run", job]:
            run(db, int(job))
        case [] | ["status"] | ["list"]:
            interactive = sys.stdin.isatty() and sys.stdout.isatty() and os.getenv("TERM", "dumb") != "dumb"
            if args.command != ["list"] and interactive:
                try:
                    curses.wrapper(lambda window: status(db, window))
                except curses.error:
                    status(db)
            else:
                status(db)
        case ["rm", job]:
            print(remove(db, int(job)))
        case ["rm", *_]:
            parser.error("usage: schedule rm ID")
        case _:
            if args.command[0] == "--":
                args.command.pop(0)
                if not args.command:
                    parser.error("expected a command after --")
            submit(db, args)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, sqlite3.Error, subprocess.SubprocessError) as exc:
        sys.exit(f"schedule: {exc}")
    except KeyboardInterrupt:
        sys.exit(130)
