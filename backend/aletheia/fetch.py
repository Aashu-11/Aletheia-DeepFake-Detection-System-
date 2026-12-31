"""Downloads pinned model files with resumable parallel ranges and checks every hash before use."""
import ssl
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from .detectors.registry import sha256_file, specs

CHUNK = 4 << 20
CONNECTIONS = 12


def _download(client: httpx.Client, url: str, target: Path) -> None:
    partial, journal = target.with_name(target.name + ".part"), target.with_name(target.name + ".journal")
    head = client.get(url, headers={"Range": "bytes=0-0"})
    head.raise_for_status()
    size = int(head.headers["Content-Range"].rsplit("/", 1)[1])
    done = set(map(int, journal.read_text().split())) if journal.exists() and partial.exists() else set()
    if not done:
        with partial.open("wb") as handle:
            handle.truncate(size)
    lock = threading.Lock()

    def piece(index: int) -> None:
        start, end = index * CHUNK, min(size, (index + 1) * CHUNK) - 1
        for attempt in range(10):
            try:
                reply = client.get(url, headers={"Range": f"bytes={start}-{end}"})
                reply.raise_for_status()
                if len(reply.content) != end - start + 1:
                    raise httpx.ReadError("short read")
                break
            except httpx.HTTPError:
                if attempt == 9:
                    raise
                time.sleep(1 + attempt)
        with lock:
            with partial.open("r+b") as handle:
                handle.seek(start)
                handle.write(reply.content)
            with journal.open("a") as handle:
                handle.write(f"{index} ")

    with ThreadPoolExecutor(CONNECTIONS) as pool:
        list(pool.map(piece, [i for i in range((size + CHUNK - 1) // CHUNK) if i not in done]))
    partial.replace(target)
    journal.unlink(missing_ok=True)


def fetch_all() -> bool:
    ok = True
    with httpx.Client(verify=ssl.create_default_context(), follow_redirects=True, timeout=60, headers={"User-Agent": "aletheia-model-fetch"}) as client:
        for spec in specs().values():
            spec.folder.mkdir(parents=True, exist_ok=True)
            for name, expected in spec.files.items():
                path = spec.path(name)
                if path.is_file() and sha256_file(path) == expected:
                    print(f"ok        {spec.key}/{name}")
                    continue
                print(f"fetching  {spec.key}/{name}", flush=True)
                remote = spec.remote.get(name, name)
                _download(client, remote if remote.startswith("https://") else f"{spec.base_url}/{remote}", path)
                if sha256_file(path) != expected:
                    path.unlink()
                    print(f"REJECTED  {spec.key}/{name}: the hash does not match")
                    ok = False
    return ok
