"""Originals stay untouched, and what is not accepted is refused with a reason."""
import hashlib
import os
import stat

import pytest

from aletheia import store
from aletheia.db import Evidence, read_session

from .conftest import png, wav


def _stored(evidence_id):
    with read_session() as db:
        item = db.get(Evidence, evidence_id)
        return store.original(item.path), item.sha256


def test_original_is_hashed_locked_and_unchanged_by_checks(people, case, drain):
    data = png()
    item = people["officer"].upload(case, "photo.png", data).json()
    path, digest = _stored(item["id"])
    assert digest == hashlib.sha256(data).hexdigest()
    assert not os.access(path, os.W_OK)
    drain()
    assert path.read_bytes() == data


def test_changed_original_is_blocked_everywhere(people, case, drain):
    item = people["officer"].upload(case, "note.txt", b"Transfer AED 48,000 today only").json()
    path, _ = _stored(item["id"])
    os.chmod(path, stat.S_IWRITE)
    path.write_bytes(b"Transfer AED 4 today only")
    drain()
    runs = people["officer"].get(f"/api/cases/{case}").json()["evidence"][0]["runs"]
    assert {r["status"] for r in runs} == {"failed"}
    assert "intake hash" in runs[0]["error"]
    assert people["officer"].get(f"/api/evidence/{item['id']}/file").status_code == 409
    assert people["officer"].post(f"/api/evidence/{item['id']}/verify").json()["matches"] is False
    assert people["officer"].post(f"/api/cases/{case}/reports", json={"language": "en"}).status_code == 409


@pytest.mark.parametrize(("name", "data", "word"), [
    ("holiday.jpg", b"MZ\x90\x00" + b"\0" * 200, "Windows program"), ("file.docx", b"PK\x03\x04" + b"\0" * 200, "archive"),
    ("empty.wav", b"", "empty"), ("noise.mp4", bytes(range(256)) * 40, "not recognised")])
def test_refused_files_are_recorded(people, case, name, data, word):
    reply = people["officer"].upload(case, name, data)
    assert reply.status_code == 415
    assert word in reply.json()["detail"]
    log = people["officer"].get(f"/api/cases/{case}/audit").json()
    assert log[0]["action"] == "evidence.rejected"


def test_type_comes_from_content_not_name(people, case):
    item = people["officer"].upload(case, "statement.pdf", wav(1)).json()
    assert item["kind"] == "audio"
    assert item["extension_mismatch"] is True


def test_path_in_name_cannot_escape(people, case):
    assert people["officer"].upload(case, "..\\..\\evil.png", png()).json()["name"] == "evil.png"


def test_size_limit(people, case, monkeypatch):
    from aletheia.config import get_settings
    monkeypatch.setattr(get_settings(), "max_upload_mb", 0)
    assert people["officer"].upload(case, "photo.png", png()).status_code == 413
