"""Each test gets its own database, evidence store and accounts. No model weights are needed."""
import io

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient
from PIL import Image

from aletheia import calibration, db
from aletheia.config import get_settings

PASSWORD = "correct horse battery"


@pytest.fixture(autouse=True)
def workspace(tmp_path, monkeypatch):
    monkeypatch.setenv("ALETHEIA_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("ALETHEIA_LLM_ENABLED", "false")
    monkeypatch.setenv("ALETHEIA_DEVICE", "cpu")
    get_settings.cache_clear()
    db.engine.cache_clear()
    db._factory.cache_clear()
    get_settings().ensure_dirs()
    db.create_all()
    monkeypatch.setattr(calibration, "_all", lambda: {
        "voice": {"weights": {"spectral": 0.0, "codec": 1.0}, "signal_at": 2.0, "clear_at": 0.0, "basis": "test"},
        "face": {"signal_at": 2.0, "clear_at": 0.0, "basis": "test"}, "synthetic": {"signal_at": 2.0, "clear_at": 0.0, "basis": "test"}})
    yield
    db.engine().dispose()
    get_settings.cache_clear()
    db.engine.cache_clear()
    db._factory.cache_clear()


class Person:
    def __init__(self, app, username):
        self.http = TestClient(app, base_url="http://localhost")
        reply = self.http.post("/api/login", json={"username": username, "password": PASSWORD})
        assert reply.status_code == 200, reply.text
        self.me = reply.json()
        self.http.headers["x-csrf-token"] = self.me["csrf"]

    def __getattr__(self, name):
        return getattr(self.http, name)

    def upload(self, case_id, name, data, **form):
        return self.http.post(f"/api/cases/{case_id}/evidence", files={"file": (name, data)}, data=form)


@pytest.fixture
def people():
    from aletheia.api import app
    from aletheia.auth import create_user
    for role in ("officer", "examiner", "supervisor", "admin"):
        create_user(role, role.title(), role, PASSWORD)
    create_user("outsider", "Outsider", "examiner", PASSWORD)
    return {name: Person(app, name) for name in ("officer", "examiner", "supervisor", "admin", "outsider")}


@pytest.fixture
def case(people):
    officer = people["officer"]
    created = officer.post("/api/cases", json={"title": "Voice request for a transfer", "category": "voice_fraud", "question": "Was the voice generated?"}).json()
    for name in ("examiner", "supervisor"):
        assert officer.post(f"/api/cases/{created['id']}/members", json={"user_id": people[name].me["id"]}).status_code == 204
    return created["id"]


@pytest.fixture
def drain():
    from aletheia.jobs import Worker
    return lambda *lanes: [Worker(lane).drain() for lane in lanes or ("light", "model")]


def wav(seconds=6.0, rate=16000, hz=220.0) -> bytes:
    t = np.arange(int(seconds * rate)) / rate
    out = io.BytesIO()
    sf.write(out, (0.3 * np.sin(2 * np.pi * hz * t)).astype(np.float32), rate, format="WAV")
    return out.getvalue()


def png(size=(320, 240), colour=(120, 160, 170)) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", size, colour).save(out, "PNG")
    return out.getvalue()
