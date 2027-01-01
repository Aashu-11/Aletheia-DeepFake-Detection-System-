"""Every sentence the server can write must have an Arabic form. The sentences are read from the source, so a new one without Arabic fails here."""
import json
import ast
import re
from pathlib import Path

import aletheia
from aletheia import locale


ROOT = Path(aletheia.__file__).parent
SINKS = {"HTTPException", "Rejected", "TooLarge", "IntegrityError", "MediaError"}
KEYWORDS = {"summary", "scope", "score_name", "score_meaning"}
SAMPLES = {"exc": "The file is empty.", "fmt or 'This'": "TIFF", "description": "a ZIP archive", "names": "1 and 2", "type(exc).__name__": "ValueError", "name": "note.txt"}


def strings(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value]
    if isinstance(node, ast.JoinedStr):
        return ["".join(p.value if isinstance(p, ast.Constant) else SAMPLES.get(ast.unparse(p.value), "7") for p in node.values)]
    if isinstance(node, ast.IfExp):
        return strings(node.body) + strings(node.orelse)
    if isinstance(node, ast.List):
        return [s for e in node.elts for s in strings(e)]
    if isinstance(node, ast.Dict):
        return [s for v in node.values for s in strings(v)]
    if isinstance(node, ast.Subscript):
        return strings(node.value)
    if isinstance(node, ast.BoolOp):
        return [s for v in node.values for s in strings(v)]
    return []


def written():
    for path in ROOT.rglob("*.py"):
        if "vendor" in path.parts or path.name == "locale.py":
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf8"))):
            found = []
            if isinstance(node, ast.Call):
                name = getattr(node.func, "id", getattr(node.func, "attr", ""))
                if name in SINKS:
                    found += [s for a in node.args for s in strings(a)]
                if name == "append" and getattr(getattr(node.func, "value", None), "id", "") == "warnings":
                    found += strings(node.args[0])
                if name == "fact":
                    found += strings(node.args[1])
                found += [s for k in node.keywords if k.arg in KEYWORDS for s in strings(k.value)]
            elif isinstance(node, ast.Assign) and getattr(node.targets[0], "id", getattr(node.targets[0], "attr", "")) in {"LIMITATIONS", "summary", "warnings", "error"}:
                found += strings(node.value)
            for text in found:
                yield path.name, text


def test_every_server_sentence_has_arabic():
    sentences = [(f, s) for f, s in written() if re.search(r"[A-Za-z]{3}", s)]
    assert len(sentences) > 80
    missing = [(f, s) for f, s in sentences if locale.rejected(s) == s]
    assert not missing


def test_every_recorded_action_has_a_name_in_both_languages():
    source = "".join(p.read_text(encoding="utf8") for p in ROOT.rglob("*.py"))
    used = set(re.findall(r'"((?:case|evidence|review|assistant|report|run)\.[a-z_]+)", case_id=', source)) | {"run.finished"}
    assert len(used) > 12 and used <= set(locale.ACTIONS["en"]) and set(locale.ACTIONS["en"]) == set(locale.ACTIONS["ar"])


def test_details_counts_and_cross_file_facts():
    assert locale.arabic("9 details to follow up; wording that shows new or changed number, urgency.") == "تفاصيل للمتابعة: 9. صياغة تدل على: رقم جديد أو متغير، استعجال."
    assert locale.arabic("E1 and E3 say AED 48,000.00, E2 says AED 45,000.00") == "E1 وE3: AED 48,000.00، وE2: AED 45,000.00"
    assert "الحساب البنكي" in locale.arabic("Bank account AE07 appears in 2 files")


def test_evidence_text_is_left_alone(people, case, drain):
    people["officer"].upload(case, "note.txt", b"Send AED 9,000. The face shows signs of manipulation.")
    drain()
    reply = people["officer"].get(f"/api/cases/{case}", headers={"Accept-Language": "ar"}).json()
    run = next(r for r in reply["evidence"][0]["runs"] if r["check"] == "text")
    assert run["summary"].startswith("تفاصيل للمتابعة")
    assert "The face shows signs of manipulation." in run["result"]["data"]["text"]
    assert all(re.search("[\u0600-\u06ff]", s) for s in run["result"]["limitations"])


def test_errors_follow_the_requested_language(people, case):
    reply = people["officer"].get("/api/cases/none", headers={"Accept-Language": "ar"})
    assert reply.status_code == 404 and reply.json()["detail"].startswith("لم يُعثر على القضية")


def test_measurement_notes_and_sample_names_are_translated():
    from aletheia import calibration, locale
    measured = json.loads(calibration.PATH.read_text("utf-8"))
    for entry in measured.values():
        note = locale.arabic(entry["basis"])
        assert note != entry["basis"] and not any(name in note for name in locale.SETS)
        assert all(h["set"] in locale.SETS for h in entry["held_out"])


def test_every_release_blocker_has_arabic():
    from aletheia import views
    runs = [{"check": check, "status": status, "needs": needs, "id": "r"} for check in locale.CHECKS["en"]
            for status, needs in (("running", None), ("completed", "review"), ("failed", "reason"))]
    texts = [b["text"] for b in views.blockers({"evidence": []})] + [b["text"] for b in views.blockers({"evidence": [{"label": "E1", "runs": runs}]})] + ["Record the overall opinion."]
    assert len(texts) > 20
    assert not [t for t in texts if locale.arabic(t) == t]
