"""Starts real worker processes, because in-process tests cannot show start-up faults."""
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from aletheia.__main__ import _supervise
from aletheia.db import Run, read_session

ROOT = Path(__file__).resolve().parent.parent


def wait(condition, seconds=60):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.3)
    return False


def test_supervised_worker_finishes_queued_checks(people, case, monkeypatch):
    monkeypatch.chdir(ROOT)
    people["officer"].upload(case, "note.txt", b"Send AED 9,000 today only")

    def done():
        with read_session() as db:
            return all(r.status == "completed" for r in db.query(Run))
    stop = threading.Event()
    thread = threading.Thread(target=_supervise, args=(["light"], stop))
    thread.start()
    try:
        assert wait(done)
    finally:
        stop.set()
        thread.join(10)


def test_worker_loads_the_model_libraries_and_stops_with_its_supervisor():
    """Loading scipy and torch while the watcher thread runs once froze on Windows."""
    code = ("import threading, sys; from aletheia.__main__ import _stop_with; threading.Thread(target=_stop_with, args=(int(sys.argv[1]),), daemon=True).start();"
            "import aletheia.detectors.voice; print('loaded', flush=True); import time; time.sleep(120)")
    supervisor = subprocess.Popen([sys._base_executable, "-I", "-c", "import time; time.sleep(120)"])
    worker = subprocess.Popen([sys.executable, "-c", code, str(supervisor.pid)], stdout=subprocess.PIPE, cwd=ROOT, env=os.environ | {"PYTHONPATH": str(ROOT)})
    try:
        line = []
        reader = threading.Thread(target=lambda: line.append(worker.stdout.readline()), daemon=True)
        reader.start()
        reader.join(90)
        assert line and line[0].strip() == b"loaded"
        if sys.platform == "win32":
            supervisor.kill()
            assert wait(lambda: worker.poll() is not None, 15)
    finally:
        supervisor.kill()
        worker.kill()
