"""HTTP API. Routes stay thin: permission check, one transaction, one audit entry."""
import mimetypes
from contextlib import asynccontextmanager
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, StringConstraints
from sqlalchemy import func, select

from . import __version__, assistant, audit, auth, calibration, jobs, locale, report, store, views
from .auth import current_user, open_case, require
from .config import get_settings
from .db import Artifact, AuditEvent, Case, CaseMember, ChatMessage, Evidence, Report, Review, Run, User, create_all, iso, now, read_session, write_session
from .detectors.registry import installed, specs
from .routing import Rejected, identify
from .schema import TERMINAL

Short = Annotated[str, StringConstraints(strip_whitespace=True, max_length=200)]
Long = Annotated[str, StringConstraints(strip_whitespace=True, max_length=5000)]
Reader = Annotated[User, Depends(current_user)]


class Login(BaseModel):
    username: Short
    password: Annotated[str, StringConstraints(max_length=256)]


class NewCase(BaseModel):
    title: Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=200)]
    reference: Short = ""
    category: Literal["voice_fraud", "impersonation", "payment_fraud", "extortion", "false_content", "document_fraud", "other"] = "other"
    summary: Long = ""
    question: Long = ""


class Rerun(BaseModel):
    check: str


class NewReview(BaseModel):
    decision: Literal["confirmed", "rejected", "inconclusive", "needs_specialist", "reason"]
    note: Long = ""


class Outcome(BaseModel):
    outcome: Literal["manipulation_supported", "manipulation_not_supported", "inconclusive", "specialist"]
    note: Annotated[str, StringConstraints(strip_whitespace=True, min_length=10, max_length=5000)]


class Question(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=2, max_length=1000)]


class NewReport(BaseModel):
    language: Literal["en", "ar"] = "en"


class NewUser(BaseModel):
    username: Short
    name: Short
    role: Literal["officer", "examiner", "supervisor", "admin"]
    password: Annotated[str, StringConstraints(max_length=256)] = Field(repr=False)


class Member(BaseModel):
    user_id: str


@asynccontextmanager
async def lifespan(_: FastAPI):
    create_all()
    yield


app = FastAPI(title="Aletheia", version=__version__, lifespan=lifespan, docs_url="/api/docs", openapi_url="/api/openapi.json", redoc_url=None)


@app.middleware("http")
async def headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
    if request.url.path.startswith("/api/docs"):
        return response
    response.headers.setdefault("Content-Security-Policy", "default-src 'self'; img-src 'self' blob: data:; media-src 'self' blob:; style-src 'self' 'unsafe-inline'; script-src 'self'; font-src 'self'; connect-src 'self'; frame-src 'self' blob:; frame-ancestors 'self'; base-uri 'none'; form-action 'self'")
    if request.url.path.startswith("/api/"):
        response.headers.setdefault("Cache-Control", "no-store")
    return response


def in_arabic(request: Request) -> bool:
    return request.headers.get("accept-language", "").lower().startswith("ar")


@app.exception_handler(store.IntegrityError)
async def integrity(request: Request, exc: store.IntegrityError):
    return JSONResponse({"detail": locale.arabic(str(exc)) if in_arabic(request) else str(exc)}, status_code=409)


@app.exception_handler(HTTPException)
async def refused(request: Request, exc: HTTPException):
    detail = exc.detail
    if in_arabic(request):
        if isinstance(detail, dict):
            detail = {"message": locale.arabic(detail["message"]), "blockers": [b | {"text": locale.arabic(b["text"])} for b in detail["blockers"]]}
        else:
            detail = locale.rejected(detail)
    return JSONResponse({"detail": detail}, status_code=exc.status_code, headers=exc.headers)


def me(user: User, csrf: str) -> dict:
    return {"id": user.id, "username": user.username, "name": user.name, "role": user.role, "csrf": csrf, "can": sorted(p for p, roles in auth.CAN.items() if user.role in roles)}


@app.post("/api/login")
def login(body: Login, response: Response):
    user, token, csrf = auth.login(body.username, body.password)
    s = get_settings()
    response.set_cookie(auth.COOKIE, token, max_age=s.session_hours * 3600, httponly=True, samesite="strict", secure=s.secure_cookies, path="/")
    return me(user, csrf)


@app.post("/api/logout", status_code=204)
def logout(request: Request, response: Response, _: Reader):
    auth.logout(request.cookies.get(auth.COOKIE))
    response.delete_cookie(auth.COOKIE, path="/")


@app.get("/api/me")
def whoami(request: Request, user: Reader):
    return me(user, request.state.csrf)


@app.get("/api/system")
def system(request: Request, _: Reader):
    models = [{"key": k, "name": s.name, "version": s.version, "source": s.source, "licence": s.licence, "trained_on": s.trained_on, "limitations": s.limitations, "installed": installed(k)} for k, s in specs().items()]
    measured = calibration.everything()
    if in_arabic(request):
        measured = {k: v | {"basis": locale.arabic(v["basis"]), "held_out": [h | {"set": locale.SETS.get(h["set"], h["set"])} for h in v.get("held_out", [])]} for k, v in measured.items()}
    return {"version": __version__, "models": models, "calibration": measured, "assistant": assistant.status(), "max_upload_mb": get_settings().max_upload_mb}


@app.get("/api/cases")
def list_cases(user: Reader):
    with read_session() as db:
        people = views.names(db)
        cases = db.scalars(select(Case).join(CaseMember, CaseMember.case_id == Case.id).where(CaseMember.user_id == user.id).order_by(Case.updated_at.desc())).all()
        out = []
        for case in cases:
            view = views.case_view(db, case, full=True)
            out.append({k: view[k] for k in ("id", "label", "reference", "title", "category", "status", "outcome", "created_at", "updated_at", "progress")} |
                       {"created_by": people.get(case.created_by, ""), "evidence": [{"label": e["label"], "kind": e["kind"], "name": e["name"]} for e in view["evidence"]],
                        "released": any(r["status"] == "released" for r in view["reports"])})
        return out


@app.post("/api/cases", status_code=201)
def create_case(body: NewCase, user: Annotated[User, Depends(require("case.create"))]):
    with write_session() as db, db.begin():
        case = Case(number=db.scalar(select(func.coalesce(func.max(Case.number), 0))) + 1, created_by=user.id, **body.model_dump())
        db.add(case)
        db.flush()
        db.add(CaseMember(case_id=case.id, user_id=user.id))
        audit.record(db, user.username, "case.created", case_id=case.id, target=case.id)
        return views.case_header(case)


@app.get("/api/cases/{case_id}")
def get_case(case_id: str, request: Request, user: Reader):
    with read_session() as db:
        view = views.case_view(db, open_case(db, case_id, user))
        view["blockers"] = views.blockers(view)
        return locale.localise(view) if in_arabic(request) else view


@app.post("/api/cases/{case_id}/members", status_code=204)
def add_member(case_id: str, body: Member, user: Annotated[User, Depends(require("case.members"))]):
    with write_session() as db, db.begin():
        open_case(db, case_id, user)
        person = db.get(User, body.user_id)
        if person is None or not person.active or person.role == "admin":
            raise HTTPException(422, "Choose an active officer, examiner or supervisor.")
        if db.get(CaseMember, (case_id, person.id)) is None:
            db.add(CaseMember(case_id=case_id, user_id=person.id))
            audit.record(db, user.username, "case.member_added", case_id=case_id, target=person.id)


@app.put("/api/cases/{case_id}/outcome", status_code=204)
def set_outcome(case_id: str, body: Outcome, user: Annotated[User, Depends(require("case.outcome"))]):
    with write_session() as db, db.begin():
        case = open_case(db, case_id, user)
        previous = case.outcome
        case.outcome, case.outcome_note = body.outcome, body.note
        audit.record(db, user.username, "case.outcome", case_id=case_id, target=case_id, outcome=body.outcome, previous=previous)


@app.post("/api/cases/{case_id}/evidence", status_code=201)
async def upload(case_id: str, user: Annotated[User, Depends(require("evidence.add"))], file: Annotated[UploadFile, File()],
                 source_type: Annotated[Literal["original", "forwarded", "unknown"], Form()] = "unknown", received_from: Annotated[str, Form(max_length=200)] = ""):
    def allowed():
        with read_session() as db:
            open_case(db, case_id, user)
    await run_in_threadpool(allowed)

    async def chunks():
        while block := await file.read(1 << 20):
            yield block

    try:
        path, digest, size = await store.receive(chunks())
    except store.TooLarge as exc:
        raise HTTPException(413, str(exc)) from exc
    name = (file.filename or "file").replace("\\", "/").rsplit("/", 1)[-1][:255]
    return await run_in_threadpool(_intake, case_id, user, path, digest, size, name, source_type, received_from.strip())


def _intake(case_id, user, path, digest, size, name, source_type, received_from):
    try:
        found = identify(path, name)
    except Rejected as exc:
        store.discard(path)
        with write_session() as db, db.begin():
            audit.record(db, user.username, "evidence.rejected", case_id=case_id, sha256=digest, name=name, reason=str(exc))
        raise HTTPException(415, f"{name}: {exc}") from exc
    except BaseException:
        store.discard(path)
        raise
    relative = store.commit(path, digest)
    with write_session() as db, db.begin():
        number = db.scalar(select(func.coalesce(func.max(Evidence.number), 0)).where(Evidence.case_id == case_id)) + 1
        item = Evidence(case_id=case_id, number=number, name=name, kind=found.kind, mime=found.mime, size=size, sha256=digest, path=relative, source_type=source_type,
                        received_from=received_from, extension_mismatch=found.extension_mismatch, uploaded_by=user.id)
        db.add(item)
        db.flush()
        runs = jobs.enqueue(db, item, found.checks, user.id)
        db.get(Case, case_id).updated_at = now()
        audit.record(db, user.username, "evidence.received", case_id=case_id, target=item.id, sha256=digest, name=name, size=size, checks=[r.check for r in runs])
        return views.evidence_view(item, {user.id: user.name}) | {"checks": found.checks}


def _evidence(db, evidence_id: str, user: User) -> Evidence:
    item = db.get(Evidence, evidence_id)
    if item is None:
        raise HTTPException(404, "That file was not found.")
    open_case(db, item.case_id, user)
    return item


@app.get("/api/evidence/{evidence_id}/file")
def evidence_file(evidence_id: str, user: Reader, download: bool = False):
    with read_session() as db:
        item = _evidence(db, evidence_id, user)
    path = store.check(item.path, item.sha256) if download else store.check_for_viewing(item.path, item.sha256)
    if download:
        with write_session() as db, db.begin():
            audit.record(db, user.username, "evidence.downloaded", case_id=item.case_id, target=item.id)
    return FileResponse(path, media_type="text/plain; charset=utf-8" if item.kind == "text" else item.mime, filename=item.name, content_disposition_type="attachment" if download else "inline",
                        headers={"Cache-Control": "private, max-age=3600"})


@app.post("/api/evidence/{evidence_id}/verify")
def verify_evidence(evidence_id: str, user: Reader):
    with read_session() as db:
        item = _evidence(db, evidence_id, user)
    ok = True
    try:
        store.check(item.path, item.sha256)
    except store.IntegrityError:
        ok = False
    with write_session() as db, db.begin():
        audit.record(db, user.username, "evidence.verified", case_id=item.case_id, target=item.id, matches=ok)
    return {"matches": ok, "sha256": item.sha256, "at": iso(now())}


@app.get("/api/artifacts/{artifact_id}")
def artifact_file(artifact_id: str, user: Reader):
    with read_session() as db:
        item = db.get(Artifact, artifact_id)
        if item is None:
            raise HTTPException(404, "That file was not found.")
        open_case(db, item.case_id, user)
    return FileResponse(store.artifact(item.path), media_type=item.mime, headers={"Cache-Control": "private, max-age=86400, immutable"})


@app.post("/api/evidence/{evidence_id}/runs", status_code=201)
def rerun(evidence_id: str, body: Rerun, user: Annotated[User, Depends(require("check.run"))]):
    with write_session() as db, db.begin():
        item = _evidence(db, evidence_id, user)
        current = db.scalar(select(Run).where(Run.evidence_id == item.id, Run.check == body.check, Run.superseded.is_(False)))
        if current is None:
            raise HTTPException(422, "That check does not apply to this file.")
        if current.status not in TERMINAL:
            raise HTTPException(409, "That check is already running.")
        run = jobs.enqueue(db, item, [body.check], user.id)[0]
        audit.record(db, user.username, "run.requested", case_id=item.case_id, target=run.id, check=body.check, replaces=current.id)
        return {"id": run.id, "label": run.label}


def _run(db, run_id: str, user: User) -> Run:
    run = db.get(Run, run_id)
    if run is None:
        raise HTTPException(404, "That check was not found.")
    open_case(db, run.case_id, user)
    return run


@app.post("/api/runs/{run_id}/cancel", status_code=204)
def cancel(run_id: str, user: Annotated[User, Depends(require("check.run"))]):
    with write_session() as db, db.begin():
        run = _run(db, run_id, user)
        if run.status in TERMINAL:
            raise HTTPException(409, "That check has already finished.")
        run.status, run.finished_at, run.error = "cancelled", now(), f"Cancelled by {user.name}."
        audit.record(db, user.username, "run.cancelled", case_id=run.case_id, target=run.id)


@app.post("/api/runs/{run_id}/reviews", status_code=201)
def add_review(run_id: str, body: NewReview, user: Annotated[User, Depends(require("review.write"))]):
    with write_session() as db, db.begin():
        run = _run(db, run_id, user)
        if run.superseded:
            raise HTTPException(409, "A newer run has replaced this one. Review that instead.")
        if run.status not in TERMINAL:
            raise HTTPException(409, "Wait for the check to finish.")
        if (body.decision == "reason") != (run.status != "completed"):
            raise HTTPException(422, "Record a reason for a check with no result, or a decision for a check with one.")
        if len(body.note) < 5:
            raise HTTPException(422, "Add a short note explaining the decision.")
        review = Review(case_id=run.case_id, evidence_id=run.evidence_id, run_id=run.id, author_id=user.id, decision=body.decision, note=body.note)
        db.add(review)
        db.flush()
        audit.record(db, user.username, "review.recorded", case_id=run.case_id, target=run.id, decision=body.decision)
        return views.review_view(review, {user.id: user.name})


@app.get("/api/cases/{case_id}/chat")
def chat_history(case_id: str, user: Reader):
    with read_session() as db:
        open_case(db, case_id, user)
        people = views.names(db)
        rows = db.scalars(select(ChatMessage).where(ChatMessage.case_id == case_id).order_by(ChatMessage.created_at)).all()
        return [{"id": m.id, "question": m.question, "answer": m.answer, "engine": m.engine, "by": people.get(m.user_id, ""), "at": iso(m.created_at)} for m in rows]


@app.post("/api/cases/{case_id}/chat", status_code=201)
def ask(case_id: str, body: Question, user: Reader):
    with read_session() as db:
        view = views.case_view(db, open_case(db, case_id, user))
        rows = db.scalars(select(ChatMessage).where(ChatMessage.case_id == case_id).order_by(ChatMessage.created_at.desc()).limit(3)).all()
        history = [{"question": m.question, "answer": m.answer} for m in reversed(rows)]
    reply, engine = assistant.answer(view, body.question, history)
    with write_session() as db, db.begin():
        message = ChatMessage(case_id=case_id, user_id=user.id, question=body.question, answer=reply, engine=engine)
        db.add(message)
        db.flush()
        audit.record(db, user.username, "assistant.asked", case_id=case_id, target=message.id, engine=engine)
        return {"id": message.id, "question": message.question, "answer": reply, "engine": engine, "by": user.name, "at": iso(message.created_at)}


@app.get("/api/cases/{case_id}/audit")
def case_audit(case_id: str, user: Reader, limit: Annotated[int, Query(ge=1, le=1000)] = 200):
    with read_session() as db:
        open_case(db, case_id, user)
        rows = db.scalars(select(AuditEvent).where(AuditEvent.case_id == case_id).order_by(AuditEvent.seq.desc()).limit(limit)).all()
        return audit_views(db, case_id, rows)


def audit_views(db, case_id: str, events) -> list[dict]:
    """Adds the names a reader needs. The hash covers only the stored fields, not these."""
    labels = {e.id: e.label for e in db.scalars(select(Evidence).where(Evidence.case_id == case_id))}
    subjects = {r.id: (labels[r.evidence_id], r.check) for r in db.scalars(select(Run).where(Run.case_id == case_id))} | {k: (v, None) for k, v in labels.items()}
    people = dict(db.execute(select(User.username, User.name)).all()) | {"system": "Aletheia"}
    return [{"seq": a.seq, "at": a.at, "actor": people.get(a.actor, a.actor), "action": a.action, "target": a.target, "detail": a.detail, "hash": a.entry_hash,
             "file": subjects.get(a.target, (None, None))[0], "check": subjects.get(a.target, (None, None))[1]} for a in events]


@app.get("/api/audit/verify")
def verify_audit(_: Annotated[User, Depends(require("audit.verify"))]):
    with read_session() as db:
        return audit.verify(db)


def _snapshot(db, case: Case, version: int, language: str, prepared_by: str) -> dict:
    view = views.case_view(db, case)
    pictures = dict(db.execute(select(Artifact.id, Artifact.path).where(Artifact.case_id == case.id, Artifact.mime == "image/jpeg")).all())
    events = db.scalars(select(AuditEvent).where(AuditEvent.case_id == case.id).order_by(AuditEvent.seq)).all()
    return {"version": version, "language": language, "case": view, "pictures": pictures, "prepared_by": prepared_by, "created_at": iso(now()),
            "versions": list(reversed(view["reports"])) + [{"version": version, "status": "draft", "prepared_by": prepared_by, "created_at": iso(now())}], "audit": audit_views(db, case.id, events)}


@app.post("/api/cases/{case_id}/reports", status_code=201)
def draft_report(case_id: str, body: NewReport, user: Annotated[User, Depends(require("report.draft"))]):
    with write_session() as db, db.begin():
        case = open_case(db, case_id, user)
        for item in db.scalars(select(Evidence).where(Evidence.case_id == case_id)):
            store.check(item.path, item.sha256)
        version = db.scalar(select(func.coalesce(func.max(Report.version), 0)).where(Report.case_id == case_id)) + 1
        snapshot = _snapshot(db, case, version, body.language, user.name)
        data, digest = report.render(snapshot, released=False)
        path = f"{case_id}-v{version}-draft.pdf"
        (get_settings().report_dir / path).write_bytes(data)
        item = Report(case_id=case_id, version=version, language=body.language, snapshot=snapshot, sha256=digest, path=path, prepared_by=user.id)
        db.add(item)
        db.flush()
        audit.record(db, user.username, "report.drafted", case_id=case_id, target=item.id, version=version, sha256=digest)
        return views.report_view(item, {user.id: user.name})


@app.post("/api/reports/{report_id}/release")
def release_report(report_id: str, user: Annotated[User, Depends(require("report.release"))]):
    with write_session() as db, db.begin():
        item = db.get(Report, report_id)
        if item is None:
            raise HTTPException(404, "That report was not found.")
        case = open_case(db, item.case_id, user)
        if item.status != "draft" or item.version != db.scalar(select(func.max(Report.version)).where(Report.case_id == case.id)):
            raise HTTPException(409, "Only the newest draft can be released.")
        if item.prepared_by == user.id:
            raise HTTPException(409, "The person who prepared a report cannot release it. Ask another supervisor, or have a colleague prepare it.")
        view = views.case_view(db, case)
        missing = views.blockers(view)
        if not case.outcome:
            missing.append({"text": "Record the overall opinion.", "run_id": None})
        if missing:
            raise HTTPException(409, {"message": "This report cannot be released yet.", "blockers": missing})
        for evidence in db.scalars(select(Evidence).where(Evidence.case_id == case.id)):
            store.check(evidence.path, evidence.sha256)
        fresh = _snapshot(db, case, item.version, item.language, views.names(db)[item.prepared_by])
        released_at = now()
        fresh["versions"] = [v for v in fresh["versions"] if v["version"] != item.version] + [{"version": item.version, "status": "released", "prepared_by": fresh["prepared_by"], "created_at": iso(item.created_at)}]
        fresh |= {"released_by": user.name, "released_at": iso(released_at)}
        data, digest = report.render(fresh, released=True)
        path = f"{case.id}-v{item.version}.pdf"
        (get_settings().report_dir / path).write_bytes(data)
        for older in db.scalars(select(Report).where(Report.case_id == case.id, Report.status == "released")):
            older.status = "superseded"
        item.snapshot, item.sha256, item.path, item.status, item.released_by, item.released_at = fresh, digest, path, "released", user.id, released_at
        audit.record(db, user.username, "report.released", case_id=case.id, target=item.id, version=item.version, sha256=digest)
        return views.report_view(item, views.names(db))


@app.get("/api/reports/{report_id}/file")
def report_file(report_id: str, user: Reader):
    with read_session() as db:
        item = db.get(Report, report_id)
        if item is None:
            raise HTTPException(404, "That report was not found.")
        case = open_case(db, item.case_id, user)
        name = f"{case.label}-v{item.version}{'' if item.status != 'draft' else '-draft'}.pdf"
    path = get_settings().report_dir / item.path
    if not path.is_file() or store.sha256_file(path) != item.sha256:
        raise store.IntegrityError("The stored report no longer matches its recorded hash.")
    with write_session() as db, db.begin():
        audit.record(db, user.username, "report.opened", case_id=item.case_id, target=item.id)
    return FileResponse(path, media_type="application/pdf", filename=name, content_disposition_type="inline")


@app.get("/api/users")
def list_users(user: Reader):
    with read_session() as db:
        rows = db.scalars(select(User).order_by(User.name)).all()
        if user.role != "admin":
            return [{"id": u.id, "name": u.name, "role": u.role} for u in rows if u.active and u.role != "admin"]
        return [{"id": u.id, "name": u.name, "role": u.role, "username": u.username, "active": u.active, "created_at": iso(u.created_at)} for u in rows]


@app.post("/api/users", status_code=201)
def add_user(body: NewUser, user: Annotated[User, Depends(require("users.manage"))]):
    person = auth.create_user(body.username, body.name, body.role, body.password, user.username)
    return {"id": person.id, "name": person.name, "role": person.role, "username": person.username, "active": True, "created_at": iso(person.created_at)}


@app.get("/api/{rest:path}", include_in_schema=False)
def missing(rest: str):
    raise HTTPException(404, "Not found.")


@app.get("/{path:path}", include_in_schema=False)
def web(path: str):
    root = get_settings().web_dir.resolve()
    target = (root / path).resolve()
    if path and target.is_relative_to(root) and target.is_file():
        cache = "public, max-age=31536000, immutable" if path.startswith("assets/") else "no-cache"
        return FileResponse(target, media_type=mimetypes.guess_type(target.name)[0], headers={"Cache-Control": cache})
    index = root / "index.html"
    if not index.is_file():
        raise HTTPException(404, "The web app has not been built. Run npm run build in the web folder.")
    return FileResponse(index, headers={"Cache-Control": "no-cache"})
