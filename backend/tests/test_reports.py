"""A report cannot be released past an open question, and failed checks stay visible in it."""
import io

import pytest
from pypdf import PdfReader

from aletheia.db import Run, write_session
from aletheia.jobs import detector_record
from aletheia.report import shape

from .conftest import png, wav


def finish(case_id, **by_check):
    """Give runs a fixed outcome without model weights."""
    with write_session() as db, db.begin():
        for run in db.query(Run).filter(Run.case_id == case_id, Run.superseded.is_(False)):
            status, interpretation = by_check.get(run.check, ("completed", "informational"))
            run.status, run.interpretation, run.summary = status, interpretation, f"Summary of {run.check}."
            run.error = "The graphics card ran out of memory." if status == "failed" else None
            run.detector = detector_record(run.check)
            run.result = {"refs": [], "limitations": ["A limit."], "warnings": [], "data": {"entities": []}, "scope": "All"} if status != "failed" else None


@pytest.fixture
def reviewed(people, case):
    people["officer"].upload(case, "call.wav", wav())
    finish(case, voice=("completed", "signals_found"), transcript=("failed", None))
    return case


def runs(person, case_id):
    return {r["check"]: r for e in person.get(f"/api/cases/{case_id}").json()["evidence"] for r in e["runs"]}


def test_release_needs_reviews_reasons_opinion_and_a_second_person(people, reviewed):
    officer, examiner, supervisor = people["officer"], people["examiner"], people["supervisor"]
    draft = officer.post(f"/api/cases/{reviewed}/reports", json={"language": "en"}).json()
    release = f"/api/reports/{draft['id']}/release"
    assert officer.post(release).status_code == 403
    assert len(supervisor.post(release).json()["detail"]["blockers"]) == 3

    found = runs(examiner, reviewed)
    assert found["voice"]["needs"] == "review"
    assert found["transcript"]["needs"] == "reason"
    assert examiner.post(f"/api/runs/{found['voice']['id']}/reviews", json={"decision": "confirmed", "note": "Heard it at 8 seconds."}).status_code == 201
    assert examiner.post(f"/api/runs/{found['transcript']['id']}/reviews", json={"decision": "confirmed", "note": "Not a valid choice."}).status_code == 422
    assert examiner.post(f"/api/runs/{found['transcript']['id']}/reviews", json={"decision": "reason", "note": "Transcribed by hand."}).status_code == 201
    assert len(supervisor.post(release).json()["detail"]["blockers"]) == 1
    assert supervisor.put(f"/api/cases/{reviewed}/outcome", json={"outcome": "inconclusive", "note": "The original is still needed."}).status_code == 204
    done = supervisor.post(release)
    assert done.status_code == 200, done.text
    assert done.json()["status"] == "released"
    text = "".join(p.extract_text() for p in PdfReader(io.BytesIO(examiner.get(f"/api/reports/{draft['id']}/file").content)).pages)
    assert "Transcribed by hand" in text
    assert "ran out of memory" in text


def test_nobody_releases_their_own_report(people, reviewed):
    supervisor = people["supervisor"]
    draft = supervisor.post(f"/api/cases/{reviewed}/reports", json={"language": "en"}).json()
    assert supervisor.post(f"/api/reports/{draft['id']}/release").status_code == 409


def test_officers_cannot_review(people, reviewed):
    run = runs(people["officer"], reviewed)["voice"]
    assert people["officer"].post(f"/api/runs/{run['id']}/reviews", json={"decision": "confirmed", "note": "I agree with this."}).status_code == 403


def test_running_again_reopens_the_review(people, reviewed):
    examiner = people["examiner"]
    run = runs(examiner, reviewed)["voice"]
    examiner.post(f"/api/runs/{run['id']}/reviews", json={"decision": "confirmed", "note": "Heard it at 8 seconds."})
    evidence = examiner.get(f"/api/cases/{reviewed}").json()["evidence"][0]["id"]
    assert examiner.post(f"/api/evidence/{evidence}/runs", json={"check": "voice"}).status_code == 201
    finish(reviewed, voice=("completed", "signals_found"), transcript=("failed", None))
    assert runs(examiner, reviewed)["voice"]["needs"] == "review"


@pytest.mark.parametrize("language", ["en", "ar"])
def test_draft_renders_in_both_languages(people, case, language):
    people["officer"].upload(case, "receipt.png", png())
    people["officer"].upload(case, "رسالة.txt", "عاجل حوّل ٤٨٬٠٠٠ درهم".encode())
    finish(case, face=("not_applicable", None), synthetic=("completed", "no_signals_found"))
    draft = people["officer"].post(f"/api/cases/{case}/reports", json={"language": language})
    assert draft.status_code == 201, draft.text
    data = people["officer"].get(f"/api/reports/{draft.json()['id']}/file").content
    assert len(PdfReader(io.BytesIO(data)).pages) >= 2


def test_lost_worker_is_retried_once_then_shown_as_failed(people, case):
    from datetime import timedelta

    from aletheia.db import now
    from aletheia.jobs import recover
    people["officer"].upload(case, "note.txt", b"hello there")
    for expected in ("queued", "failed"):
        with write_session() as db, db.begin():
            run = db.query(Run).filter(Run.check == "text").one()
            run.status, run.attempts, run.heartbeat_at = "running", run.attempts + 1, now() - timedelta(minutes=5)
        with write_session() as db, db.begin():
            recover(db)
        with write_session() as db:
            assert db.query(Run).filter(Run.check == "text").one().status == expected


def test_report_names_every_model_that_took_part(people, reviewed):
    draft = people["officer"].post(f"/api/cases/{reviewed}/reports", json={"language": "en"}).json()
    pages = PdfReader(io.BytesIO(people["officer"].get(f"/api/reports/{draft['id']}/file").content)).pages
    text = " ".join(" ".join(p.extract_text() for p in pages).split())
    for model in detector_record("voice")["models"]:
        assert model["version"] in text and next(iter(d for f, d in model["files"].items() if f.endswith((".safetensors", ".bin", ".onnx", ".ckpt", ".pt"))))[:16] in text


def test_arabic_layout_keeps_time_ranges_and_minus_signs_in_order():
    assert "00:00.0–00:26.0" in shape("الوجه 1، 00:00.0–00:26.0", "R")
    assert "-0.326" in shape("لا مؤشرات عند أو تحت -0.326.", "R")
