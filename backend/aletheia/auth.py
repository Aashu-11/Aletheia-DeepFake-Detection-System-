"""Accounts, sessions and permission checks."""
import hashlib
import hmac
import secrets
from datetime import timedelta

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError
from fastapi import Depends, HTTPException, Request
from sqlalchemy import delete, func, select

from . import audit
from .config import get_settings
from .db import Case, CaseMember, Session, User, now, read_session, write_session

COOKIE = "aletheia_session"
ROLES = ("officer", "examiner", "supervisor", "admin")
CAN = {
    "case.create": {"officer", "examiner", "supervisor"}, "evidence.add": {"officer", "examiner", "supervisor"}, "check.run": {"officer", "examiner", "supervisor"},
    "review.write": {"examiner", "supervisor"}, "report.draft": {"officer", "examiner", "supervisor"}, "report.release": {"supervisor"},
    "case.outcome": {"supervisor"}, "case.members": {"officer", "examiner", "supervisor"}, "users.manage": {"admin"}, "audit.verify": {"supervisor", "admin"},
}
_hasher = PasswordHasher()
_DUMMY = _hasher.hash(secrets.token_hex(16))


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def hash_password(password: str) -> str:
    if len(password) < 12:
        raise HTTPException(422, "Use at least 12 characters for the password.")
    return _hasher.hash(password)


def login(username: str, password: str) -> tuple[User, str, str]:
    settings = get_settings()
    failure = HTTPException(401, "The username or password is not correct.")
    denied = None
    with write_session() as db, db.begin():
        user = db.scalar(select(User).where(User.username == username.strip().lower()))
        if user and user.locked_until and user.locked_until > now():
            raise HTTPException(429, "This account is locked for a few minutes after too many attempts.")
        try:
            _hasher.verify(user.password_hash if user else _DUMMY, password)
            valid = user is not None and user.active
        except (VerificationError, InvalidHashError):
            valid = False
        if not valid:
            if user:
                user.failed_logins += 1
                if user.failed_logins >= settings.max_failed_logins:
                    user.locked_until, user.failed_logins = now() + timedelta(minutes=settings.lockout_minutes), 0
            audit.record(db, username[:64] or "unknown", "login.failed")
            denied = failure
        else:
            user.failed_logins, user.locked_until = 0, None
            token, csrf = secrets.token_urlsafe(32), secrets.token_urlsafe(24)
            db.execute(delete(Session).where(Session.expires_at < now()))
            db.add(Session(token_hash=_hash(token), user_id=user.id, csrf=csrf, expires_at=now() + timedelta(hours=settings.session_hours)))
            audit.record(db, user.username, "login")
    if denied:
        raise denied
    return user, token, csrf


def logout(token: str | None) -> None:
    if token:
        with write_session() as db, db.begin():
            db.execute(delete(Session).where(Session.token_hash == _hash(token)))


def current_user(request: Request) -> User:
    token = request.cookies.get(COOKIE)
    with read_session() as db:
        session = db.get(Session, _hash(token)) if token else None
        user = db.get(User, session.user_id) if session and session.expires_at > now() else None
    if user is None or not user.active:
        raise HTTPException(401, "Sign in to continue.")
    if request.method not in ("GET", "HEAD") and not hmac.compare_digest(request.headers.get("x-csrf-token", ""), session.csrf):
        raise HTTPException(403, "This page is out of date. Reload it and try again.")
    request.state.csrf = session.csrf
    return user


def require(permission: str):
    def dependency(user: User = Depends(current_user)) -> User:
        if user.role not in CAN[permission]:
            raise HTTPException(403, "Your role does not allow this.")
        return user
    return dependency


def open_case(db, case_id: str, user: User) -> Case:
    """Non-members get the same answer as for a case that does not exist."""
    case = db.get(Case, case_id)
    if case is None or db.get(CaseMember, (case_id, user.id)) is None:
        raise HTTPException(404, "That case was not found, or you are not a member of it.")
    return case


def create_user(username: str, name: str, role: str, password: str, actor: str = "system") -> User:
    username = username.strip().lower()
    if role not in ROLES:
        raise HTTPException(422, "Unknown role.")
    if not username.replace(".", "").replace("-", "").isalnum() or not name.strip():
        raise HTTPException(422, "Enter a name, and a username made of letters, numbers, dots or dashes.")
    with write_session() as db, db.begin():
        if db.scalar(select(func.count()).select_from(User).where(User.username == username)):
            raise HTTPException(409, "That username is taken.")
        user = User(username=username, name=name.strip(), role=role, password_hash=hash_password(password))
        db.add(user)
        db.flush()
        audit.record(db, actor, "user.created", target=user.id, role=role)
    return user
