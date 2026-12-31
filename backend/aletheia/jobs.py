"""Job queue on the database, and the worker that runs checks in its own process."""
import importlib
import logging
import os
import platform
import threading
import time
from datetime import timedelta

from sqlalchemy import func, select, update

from . import __version__, audit, store
from .checks.base import Context
from .config import get_settings
from .db import Artifact, Evidence, Run, new_id, now, read_session, write_session
from .detectors.registry import ModelUnavailable, specs, verify
from .media import MediaError
from .routing import LANES
from .schema import TERMINAL, CheckResult

log = logging.getLogger("aletheia.worker")
MODELS_FOR = {"voice": ("voice_spectral", "voice_codec"), "face": ("face_manipulation", "face_locator"), "synthetic": ("synthetic_image",), "transcript": ("whisper",), "ocr": ("ocr",)}
CHECK_VERSION = "1.0.0"


class Cancelled(Exception):
    """The run was cancelled while it was working."""


def enqueue(db, evidence: Evidence, checks: list[str], user_id: str) -> list[Run]:
    number = db.scalar(select(func.coalesce(func.max(Run.number), 0)).where(Run.case_id == evidence.case_id))
    runs = []
    for check in checks:
        db.execute(update(Run).where(Run.evidence_id == evidence.id, Run.check == check, Run.superseded.is_(False)).values(superseded=True))
        number += 1
        run = Run(case_id=evidence.case_id, evidence_id=evidence.id, number=number, check=check, lane=LANES[check], requested_by=user_id)
        db.add(run)
        runs.append(run)
    db.flush()
    return runs


def detector_record(check: str) -> dict:
    record = {"check": check, "check_version": CHECK_VERSION, "app_version": __version__, "python": platform.python_version()}
    if check in MODELS_FOR:
        from .detectors.runtime import hardware
        chosen = [specs()[key] for key in MODELS_FOR[check]]
        record["model"] = ", ".join(spec.name for spec in chosen)
        record["models"] = [{"name": spec.name, "version": spec.version, "source": spec.source, "revision": spec.revision, "licence": spec.licence, "files": spec.files} for spec in chosen]
        record["hardware"] = hardware()
    return record


def recover(db) -> int:
    """Return runs whose worker disappeared to the queue once, then fail them visibly."""
    settings = get_settings()
    stale = now() - timedelta(seconds=settings.worker_lost_seconds)
    lost = db.scalars(select(Run).where(Run.status == "running", Run.heartbeat_at < stale)).all()
    for run in lost:
        if run.attempts <= settings.max_infrastructure_retries:
            run.status, run.worker, run.progress = "queued", None, 0.0
            audit.record(db, "system", "run.requeued", case_id=run.case_id, target=run.id, reason="worker lost")
        else:
            run.status, run.error, run.finished_at = "failed", "The analysis worker stopped twice while running this check.", now()
            audit.record(db, "system", "run.failed", case_id=run.case_id, target=run.id, reason="worker lost")
    return len(lost)


class Worker:
    def __init__(self, lane: str):
        self.lane = lane
        self.name = f"{lane}-{os.getpid()}"
        self.current: str | None = None
        self.started = 0.0

    def claim(self) -> str | None:
        with write_session() as db, db.begin():
            recover(db)
            run = db.scalar(select(Run).where(Run.status == "queued", Run.lane == self.lane).order_by(Run.queued_at, Run.number).limit(1).with_for_update(skip_locked=True))
            if run is None:
                return None
            run.status, run.worker, run.attempts = "running", self.name, run.attempts + 1
            run.started_at = run.heartbeat_at = now()
            return run.id

    def _watch(self) -> None:
        settings = get_settings()
        cancelled_since = None
        while True:
            time.sleep(settings.heartbeat_seconds)
            run_id = self.current
            if run_id is None:
                cancelled_since = None
                continue
            try:
                with write_session() as db, db.begin():
                    run = db.get(Run, run_id)
                    if run.status == "running":
                        run.heartbeat_at = now()
                        if time.monotonic() - self.started > settings.run_timeout_seconds:
                            run.status, run.finished_at = "failed", now()
                            run.error = f"The check did not finish within {settings.run_timeout_seconds // 60} minutes and was stopped."
                            audit.record(db, "system", "run.failed", case_id=run.case_id, target=run.id, reason="timeout")
                            cancelled_since = 0.0
                    elif run.status in TERMINAL and self.current == run_id:
                        cancelled_since = time.monotonic() if cancelled_since is None else cancelled_since
            except Exception:
                log.exception("heartbeat failed")
                continue
            if cancelled_since is not None and time.monotonic() - cancelled_since > 15:
                log.warning("stopping a check that did not stop by itself")
                os._exit(3)

    def _progress(self, run_id: str):
        last = [0.0]

        def report(value: float) -> None:
            if time.monotonic() - last[0] < 0.7:
                return
            last[0] = time.monotonic()
            with write_session() as db, db.begin():
                run = db.get(Run, run_id)
                if run.status != "running":
                    raise Cancelled
                run.progress = round(float(min(max(value, 0), 0.99)), 3)
        return report

    def execute(self, run_id: str) -> None:
        self.current, self.started = run_id, time.monotonic()
        saved: list[Artifact] = []
        with read_session() as db:
            run = db.get(Run, run_id)
            evidence = run.evidence
            check, case_id = run.check, run.case_id

        def save(kind: str, data: bytes, suffix: str, mime: str, recipe: dict) -> str:
            artifact_id = new_id("art")
            path, digest = store.write_artifact(case_id, artifact_id, suffix, data)
            saved.append(Artifact(id=artifact_id, case_id=case_id, evidence_id=evidence.id, run_id=run_id, kind=kind, mime=mime, sha256=digest, path=path,
                                  recipe=recipe | {"source_sha256": evidence.sha256}))
            return artifact_id

        result, error, detector = None, None, None
        try:
            path = store.check(evidence.path, evidence.sha256)
            detector = detector_record(check)
            for key in MODELS_FOR.get(check, ()):
                verify(key)
            context = Context(path, evidence.kind, evidence.name, evidence.sha256, evidence.size, evidence.source_type, save, self._progress(run_id))
            result = CheckResult.model_validate(importlib.import_module(f"aletheia.checks.{check}").run(context))
            store.check(evidence.path, evidence.sha256)
        except Cancelled:
            pass
        except (ModelUnavailable, MediaError, store.IntegrityError) as exc:
            error = str(exc)
        except Exception as exc:
            log.exception("check %s failed", check)
            memory = "out of memory" in str(exc).lower()
            error = "The graphics card ran out of memory." if memory else f"The check stopped unexpectedly ({type(exc).__name__})."
        finally:
            self._finish(run_id, result, error, detector, saved)
            self.current = None

    def _finish(self, run_id, result, error, detector, saved) -> None:
        with write_session() as db, db.begin():
            run = db.get(Run, run_id)
            if run.status != "running":
                for artifact in saved:
                    store.artifact(artifact.path).unlink(missing_ok=True)
                return
            run.finished_at, run.detector = now(), detector
            if result is None:
                run.status, run.error = "failed", error or "The check stopped unexpectedly."
            else:
                db.add_all(saved)
                run.status, run.interpretation, run.summary, run.progress = result.status, result.interpretation, result.summary, 1.0
                run.result = result.model_dump(exclude={"status", "interpretation", "summary"}, exclude_none=True)
            audit.record(db, "system", f"run.{'failed' if result is None else 'finished'}", case_id=run.case_id, target=run.id, check=run.check, status=run.status,
                         interpretation=run.interpretation, error=run.error)

    def loop(self) -> None:
        threading.Thread(target=self._watch, daemon=True).start()
        log.info("worker %s ready", self.name)
        while True:
            try:
                run_id = self.claim()
            except Exception:
                log.exception("could not claim work")
                time.sleep(2)
                continue
            if run_id:
                self.execute(run_id)
            else:
                time.sleep(0.5)

    def drain(self) -> int:
        count = 0
        while run_id := self.claim():
            self.execute(run_id)
            count += 1
        return count
