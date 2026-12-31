"""Append-only, hash-chained audit log."""
import hashlib
import json

from sqlalchemy import select, text
from sqlalchemy.orm import Session as DbSession

from .db import AuditEvent, engine, iso, now

GENESIS = "0" * 64


def _digest(event: AuditEvent) -> str:
    body = [event.seq, event.at, event.actor, event.action, event.case_id, event.target, event.detail, event.previous_hash]
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def record(db: DbSession, actor: str, action: str, *, case_id: str | None = None, target: str | None = None, **detail) -> AuditEvent:
    """Must run inside write_session so the chain cannot fork."""
    if engine().dialect.name == "postgresql":
        db.execute(text("SELECT pg_advisory_xact_lock(74201)"))
    db.flush()
    last = db.scalar(select(AuditEvent).order_by(AuditEvent.seq.desc()).limit(1))
    event = AuditEvent(seq=(last.seq + 1) if last else 1, at=iso(now()), actor=actor, action=action, case_id=case_id, target=target,
                       detail=json.loads(json.dumps(detail, default=str)), previous_hash=last.entry_hash if last else GENESIS)
    event.entry_hash = _digest(event)
    db.add(event)
    db.flush()
    return event


def verify(db: DbSession) -> dict:
    previous, count = GENESIS, 0
    for event in db.scalars(select(AuditEvent).order_by(AuditEvent.seq)).yield_per(500):
        count += 1
        if event.seq != count or event.previous_hash != previous or event.entry_hash != _digest(event):
            return {"ok": False, "entries": count, "broken_at": event.seq, "head": previous}
        previous = event.entry_hash
    return {"ok": True, "entries": count, "broken_at": None, "head": previous}
