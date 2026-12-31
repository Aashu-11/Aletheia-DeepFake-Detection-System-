"""Sign-in, roles, case membership and the audit chain."""
from sqlalchemy import text

from aletheia import audit
from aletheia.db import engine, read_session

from .conftest import png


def test_outsiders_cannot_tell_a_case_exists(people, case):
    outsider = people["outsider"]
    assert outsider.get(f"/api/cases/{case}").status_code == 404
    assert outsider.get("/api/cases/case_missing").json() == outsider.get(f"/api/cases/{case}").json()
    assert outsider.upload(case, "a.png", png()).status_code == 404
    assert outsider.get(f"/api/cases/{case}/audit").status_code == 404
    item = people["officer"].upload(case, "a.png", png()).json()
    assert outsider.get(f"/api/evidence/{item['id']}/file").status_code == 404


def test_administrators_do_not_see_cases(people, case):
    assert people["admin"].get(f"/api/cases/{case}").status_code == 404
    assert people["admin"].post("/api/cases", json={"title": "Not allowed"}).status_code == 403


def test_roles(people, case):
    assert people["officer"].put(f"/api/cases/{case}/outcome", json={"outcome": "inconclusive", "note": "long enough note"}).status_code == 403
    assert people["examiner"].post("/api/users", json={"username": "x", "name": "X", "role": "admin", "password": "a" * 14}).status_code == 403


def test_csrf_token_is_required(people, case):
    officer = people["officer"]
    del officer.http.headers["x-csrf-token"]
    assert officer.post("/api/cases", json={"title": "Forged request"}).status_code == 403


def test_lockout_after_failed_logins(people):
    for _ in range(5):
        assert people["admin"].post("/api/login", json={"username": "officer", "password": "wrong"}).status_code == 401
    assert people["admin"].post("/api/login", json={"username": "officer", "password": "correct horse battery"}).status_code == 429


def test_audit_chain_finds_edits_and_deletions(people, case):
    with read_session() as db:
        assert audit.verify(db)["ok"]
    with engine().begin() as raw:
        raw.execute(text("UPDATE audit_events SET actor = 'someone' WHERE seq = 3"))
    with read_session() as db:
        result = audit.verify(db)
    assert result["ok"] is False
    assert result["broken_at"] == 3


def test_audit_chain_finds_a_removed_entry(people, case):
    with engine().begin() as raw:
        raw.execute(text("DELETE FROM audit_events WHERE seq = 2"))
    assert people["supervisor"].get("/api/audit/verify").json()["ok"] is False
