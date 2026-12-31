"""Builds the read models shared by the API, the assistant and the report."""
from sqlalchemy import select

from . import facts
from . import locale as words
from .db import Case, CaseMember, Evidence, Report, Review, Run, User, iso
from .routing import CHECK_ORDER

DECISIONS = {"confirmed": "Agree with the result", "rejected": "Disagree with the result", "inconclusive": "Cannot be decided", "needs_specialist": "Needs a specialist", "reason": "Reason recorded"}


def names(db) -> dict[str, str]:
    return dict(db.execute(select(User.id, User.name)).all())


def run_view(run: Run, evidence: Evidence, reviews: list[Review], people: dict[str, str], full: bool = True) -> dict:
    view = {
        "id": run.id, "label": run.label, "evidence_id": run.evidence_id, "evidence_label": evidence.label, "check": run.check, "status": run.status,
        "interpretation": run.interpretation, "progress": run.progress, "summary": run.summary, "error": run.error, "superseded": run.superseded, "attempts": run.attempts,
        "queued_at": iso(run.queued_at), "started_at": iso(run.started_at), "finished_at": iso(run.finished_at),
        "reviews": [review_view(r, people) for r in reviews if r.run_id == run.id],
    }
    view["needs"] = need(run, view["reviews"])
    if full:
        view |= {"result": run.result, "detector": run.detector}
    return view


def need(run: Run, reviews: list[dict]) -> str | None:
    """What a person still has to do before a report can be released."""
    if run.superseded or run.status in ("queued", "running"):
        return None
    if run.status in ("failed", "cancelled", "unsupported"):
        return None if any(r["decision"] == "reason" for r in reviews) else "reason"
    if run.interpretation in ("signals_found", "inconclusive"):
        return None if any(r["decision"] != "reason" for r in reviews) else "review"
    return None


def review_view(review: Review, people: dict[str, str]) -> dict:
    return {"id": review.id, "run_id": review.run_id, "decision": review.decision, "decision_label": DECISIONS[review.decision], "note": review.note,
            "author": people.get(review.author_id, ""), "at": iso(review.created_at)}


def evidence_view(item: Evidence, people: dict[str, str]) -> dict:
    return {"id": item.id, "label": item.label, "name": item.name, "kind": item.kind, "mime": item.mime, "size": item.size, "sha256": item.sha256, "source_type": item.source_type,
            "received_from": item.received_from, "extension_mismatch": item.extension_mismatch, "received_at": iso(item.received_at), "uploaded_by": people.get(item.uploaded_by, "")}


def report_view(report: Report, people: dict[str, str]) -> dict:
    return {"id": report.id, "version": report.version, "status": report.status, "language": report.language, "sha256": report.sha256, "prepared_by": people.get(report.prepared_by, ""),
            "released_by": people.get(report.released_by, "") if report.released_by else None, "created_at": iso(report.created_at), "released_at": iso(report.released_at)}


def case_header(case: Case) -> dict:
    return {"id": case.id, "label": case.label, "reference": case.reference, "title": case.title, "category": case.category, "summary": case.summary, "question": case.question,
            "status": case.status, "outcome": case.outcome, "outcome_note": case.outcome_note, "created_at": iso(case.created_at), "updated_at": iso(case.updated_at)}


def case_view(db, case: Case, full: bool = True) -> dict:
    people = names(db)
    reviews = db.scalars(select(Review).where(Review.case_id == case.id).order_by(Review.created_at)).all()
    runs = db.scalars(select(Run).where(Run.case_id == case.id, Run.superseded.is_(False))).all()
    evidence = db.scalars(select(Evidence).where(Evidence.case_id == case.id).order_by(Evidence.number)).all()
    by_id = {e.id: e for e in evidence}
    order = {c: i for i, c in enumerate(CHECK_ORDER)}
    run_views = [run_view(r, by_id[r.evidence_id], reviews, people, full) for r in sorted(runs, key=lambda r: (by_id[r.evidence_id].number, order[r.check]))]
    items = []
    for e in evidence:
        items.append(evidence_view(e, people) | {"runs": [r for r in run_views if r["evidence_id"] == e.id]})
    sources = [{"evidence": by_id[r.evidence_id].label, "run": r.label, "entities": r.result["data"]["entities"]}
               for r in sorted(runs, key=lambda r: by_id[r.evidence_id].number) if r.status == "completed" and r.check in ("text", "ocr", "transcript") and r.result]
    members = db.execute(select(User).join(CaseMember, CaseMember.user_id == User.id).where(CaseMember.case_id == case.id).order_by(User.name)).scalars().all()
    return case_header(case) | {
        "created_by": people.get(case.created_by, ""), "evidence": items, "facts": facts.duplicates([evidence_view(e, people) for e in evidence]) + facts.compare(sources),
        "members": [{"id": m.id, "name": m.name, "role": m.role} for m in members], "progress": progress(run_views),
        "reports": [report_view(r, people) for r in db.scalars(select(Report).where(Report.case_id == case.id).order_by(Report.version.desc()))],
    }


def progress(runs: list[dict]) -> dict:
    count = lambda test: sum(1 for r in runs if test(r))
    return {
        "total": len(runs), "waiting": count(lambda r: r["status"] in ("queued", "running")), "signals": count(lambda r: r["interpretation"] == "signals_found"),
        "inconclusive": count(lambda r: r["interpretation"] == "inconclusive"), "failed": count(lambda r: r["status"] in ("failed", "cancelled")),
        "to_review": count(lambda r: r["needs"] == "review"), "to_explain": count(lambda r: r["needs"] == "reason"),
    }


def blockers(case: dict) -> list[dict]:
    """Reasons a report cannot be released yet, each pointing at the run to fix."""
    out = []
    if not case["evidence"]:
        out.append({"text": "Add at least one file.", "run_id": None})
    for item in case["evidence"]:
        for run in item["runs"]:
            where = f"{item['label']}, {words.CHECKS['en'][run['check']]}"
            if run["status"] in ("queued", "running"):
                out.append({"text": f"{where}: still being checked.", "run_id": run["id"]})
            elif run["needs"] == "review":
                out.append({"text": f"{where}: an examiner must review this result.", "run_id": run["id"]})
            elif run["needs"] == "reason":
                out.append({"text": f"{where}: record why this check has no result.", "run_id": run["id"]})
    return out
