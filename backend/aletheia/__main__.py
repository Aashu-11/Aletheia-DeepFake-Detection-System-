"""Command line: serve, worker, user, fetch-models, verify-audit."""
import argparse
import getpass
import logging
import os
import subprocess
import sys
import threading
import time


def _worker(lane: str, supervisor: int | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    if supervisor:
        threading.Thread(target=_stop_with, args=(supervisor,), daemon=True).start()
    from .jobs import Worker
    Worker(lane).loop()


def _stop_with(pid: int) -> None:
    """Exit when the supervisor does. Reading a pipe for this would freeze library loading on Windows."""
    if sys.platform == "win32":
        import ctypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.restype = ctypes.c_void_p
        kernel.WaitForSingleObject.argtypes = (ctypes.c_void_p, ctypes.c_uint32)
        handle = kernel.OpenProcess(0x00100000, False, pid)
        if handle:
            kernel.WaitForSingleObject(handle, 0xFFFFFFFF)
    else:
        while os.getppid() == pid:
            time.sleep(1)
    os._exit(0)


def _supervise(lanes: list[str], stop: threading.Event) -> None:
    """Keep one process per lane alive. A crashed or stuck check takes down only its own worker."""
    children: dict[str, subprocess.Popen] = {}
    started: dict[str, float] = {}
    delay = dict.fromkeys(lanes, 1.0)
    while not stop.is_set():
        for lane in lanes:
            child, age = children.get(lane), time.monotonic() - started.get(lane, 0)
            if child and child.poll() is None:
                if age > 60:
                    delay[lane] = 1.0
                continue
            if child and age < delay[lane]:
                continue
            if child:
                logging.getLogger("aletheia").warning("worker %s stopped with code %s, starting it again", lane, child.returncode)
                delay[lane] = min(delay[lane] * 2, 60)
            children[lane] = subprocess.Popen([sys.executable, "-m", "aletheia", "worker", lane, "--supervisor", str(os.getpid())], stdin=subprocess.DEVNULL)
            started[lane] = time.monotonic()
        stop.wait(1)
    for child in children.values():
        child.terminate()


def serve(args) -> None:
    import uvicorn

    from .config import get_settings
    from .db import create_all
    settings = get_settings()
    create_all()
    stop = threading.Event()
    thread = threading.Thread(target=_supervise, args=(["light", "model"], stop), daemon=True)
    if not args.no_workers:
        thread.start()
    try:
        uvicorn.run("aletheia.api:app", host=settings.host, port=settings.port, log_level="info", access_log=False)
    finally:
        stop.set()
        if thread.is_alive():
            thread.join(5)


def worker(args) -> None:
    from .db import create_all
    create_all()
    if args.lane != "all":
        _worker(args.lane, args.supervisor)
        return
    stop = threading.Event()
    try:
        _supervise(["light", "model"], stop)
    except KeyboardInterrupt:
        stop.set()


def user(args) -> None:
    from .auth import create_user
    from .db import create_all
    create_all()
    password = sys.stdin.readline().rstrip("\n") if args.password_stdin else getpass.getpass("Password: ")
    created = create_user(args.username, args.name, args.role, password)
    print(f"Created {created.username} ({created.role})")


def fetch_models(_) -> None:
    from .fetch import fetch_all
    sys.exit(0 if fetch_all() else 1)


def verify_audit(_) -> None:
    from . import audit
    from .db import read_session
    with read_session() as db:
        result = audit.verify(db)
    print(result)
    sys.exit(0 if result["ok"] else 1)


def main() -> None:
    parser = argparse.ArgumentParser(prog="aletheia")
    commands = parser.add_subparsers(required=True)
    p = commands.add_parser("serve", help="run the API, the web app and the analysis workers")
    p.add_argument("--no-workers", action="store_true")
    p.set_defaults(run=serve)
    p = commands.add_parser("worker", help="run analysis workers only")
    p.add_argument("lane", choices=["light", "model", "all"])
    p.add_argument("--supervisor", type=int, help=argparse.SUPPRESS)
    p.set_defaults(run=worker)
    p = commands.add_parser("user", help="create an account")
    p.add_argument("username")
    p.add_argument("--name", required=True)
    p.add_argument("--role", required=True, choices=["officer", "examiner", "supervisor", "admin"])
    p.add_argument("--password-stdin", action="store_true")
    p.set_defaults(run=user)
    commands.add_parser("fetch-models", help="download and verify the pinned models").set_defaults(run=fetch_models)
    commands.add_parser("verify-audit", help="check the audit chain").set_defaults(run=verify_audit)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
