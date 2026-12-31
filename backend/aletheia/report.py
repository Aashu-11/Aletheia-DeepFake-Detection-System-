"""Builds the PDF report from a frozen snapshot of the case. Software findings, summaries and human decisions stay separate."""
import hashlib
import io
import json
import re
from functools import lru_cache
from pathlib import Path
from xml.sax.saxutils import escape

import arabic_reshaper
from bidi.algorithm import get_display
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from . import store
from .entities import direction
from .locale import ACTIONS, CHECKS, localise

INK, MUTED, RULE, TINT = colors.HexColor("#14212b"), colors.HexColor("#54636e"), colors.HexColor("#cfd6da"), colors.HexColor("#f2f5f5")
WIDTH = A4[0] - 36 * mm
FRAME_PAD = 6

EN = {
    "title": "Digital evidence analysis report", "draft": "PRELIMINARY: NOT RELEASED", "page": "Page {a} of {b}", "version": "Version {v}",
    "s1": "Case", "s2": "Request", "s3": "Evidence received", "s4": "File details and provenance", "s5": "Checks performed", "s6": "Findings", "s7": "Checks without a result",
    "s8": "Limits of each method", "s9": "Examiner decisions", "s10": "Overall opinion", "s11": "Sign-off", "s12": "Report versions", "s13": "Annex: activity record", "sx": "Details shared between files",
    "case": "Case number", "ref": "Agency reference", "cat": "Category", "opened": "Opened", "by": "Opened by", "members": "Team", "question": "Question asked", "summary": "Circumstances",
    "file": "File", "type": "Type", "size": "Size", "received": "Received", "from": "Received from", "source": "Copy", "sha": "SHA-256", "check": "Check", "status": "Status", "result": "Result", "model": "Model and version",
    "decision": "Decision", "examiner": "Examiner", "note": "Note", "date": "Date", "none": "None.", "score": "score", "prepared": "Prepared by", "released": "Released by", "not_released": "Not released",
    "original": "Original", "forwarded": "Forwarded copy", "unknown": "Not known", "outcome": "Outcome", "no_outcome": "No overall opinion has been recorded.", "event": "Event", "person": "Person", "entry": "Entry hash",
    "caution": "Automated checks look for traces. They do not establish that a file is genuine or false, and a finding is not proof. “No signals found” does not mean genuine. This software has not been validated as a forensic method.",
    "hash_note": "The hash shows the file has not changed since it was received by this system. It says nothing about how it was handled before.",
    "score_note": "Scores are raw model outputs. They are not probabilities.", "thresholds": "Decision points", "signal_at": "signals at or above", "clear_at": "no signals at or below",
}
AR = {
    "title": "تقرير تحليل الأدلة الرقمية", "draft": "أولي: لم يُعتمد", "page": "صفحة {a} من {b}", "version": "الإصدار {v}",
    "s1": "القضية", "s2": "الطلب", "s3": "الأدلة المستلمة", "s4": "تفاصيل الملفات ومصدرها", "s5": "الفحوصات المنفذة", "s6": "النتائج", "s7": "فحوصات بلا نتيجة",
    "s8": "حدود كل طريقة", "s9": "قرارات الفاحص", "s10": "الرأي العام", "s11": "الاعتماد", "s12": "إصدارات التقرير", "s13": "ملحق: سجل النشاط", "sx": "تفاصيل مشتركة بين الملفات",
    "case": "رقم القضية", "ref": "مرجع الجهة", "cat": "الفئة", "opened": "تاريخ الفتح", "by": "فُتحت بواسطة", "members": "الفريق", "question": "السؤال المطروح", "summary": "الملابسات",
    "file": "الملف", "type": "النوع", "size": "الحجم", "received": "تاريخ الاستلام", "from": "مستلم من", "source": "النسخة", "sha": "SHA-256", "check": "الفحص", "status": "الحالة", "result": "النتيجة", "model": "النموذج والإصدار",
    "decision": "القرار", "examiner": "الفاحص", "note": "ملاحظة", "date": "التاريخ", "none": "لا يوجد.", "score": "الدرجة", "prepared": "أعده", "released": "اعتمده", "not_released": "لم يُعتمد",
    "original": "أصلية", "forwarded": "معاد توجيهها", "unknown": "غير معروف", "outcome": "الخلاصة", "no_outcome": "لم يُسجل رأي عام.", "event": "الحدث", "person": "الشخص", "entry": "بصمة السجل",
    "caution": "تبحث الفحوصات الآلية عن آثار فقط. وهي لا تثبت أن الملف أصلي أو مزيف، والنتيجة ليست دليلاً قاطعاً. عبارة «لم يُعثر على مؤشرات» لا تعني أن الملف أصلي. لم يُعتمد هذا البرنامج كطريقة جنائية.",
    "hash_note": "تُظهر البصمة أن الملف لم يتغير منذ أن استلمه هذا النظام، ولا تدل على كيفية التعامل معه قبل ذلك.",
    "score_note": "الدرجات مخرجات خام للنموذج وليست احتمالات.", "thresholds": "نقاط القرار", "signal_at": "مؤشرات عند أو فوق", "clear_at": "لا مؤشرات عند أو تحت",
}
RESULTS = {"en": {"signals_found": "Signals found", "no_signals_found": "No signals found", "inconclusive": "Inconclusive", "informational": "Information only"},
           "ar": {"signals_found": "وُجدت مؤشرات", "no_signals_found": "لم يُعثر على مؤشرات", "inconclusive": "غير حاسم", "informational": "للعلم فقط"}}
STATUS = {"en": {"completed": "Completed", "failed": "Failed", "not_applicable": "Not applicable", "unsupported": "Not supported", "cancelled": "Cancelled", "queued": "Not run", "running": "Not finished"},
          "ar": {"completed": "مكتمل", "failed": "فشل", "not_applicable": "لا ينطبق", "unsupported": "غير مدعوم", "cancelled": "أُلغي", "queued": "لم يُنفذ", "running": "لم يكتمل"}}
CATEGORIES = {"en": {"voice_fraud": "Voice fraud", "impersonation": "Impersonation", "payment_fraud": "Payment fraud", "extortion": "Extortion", "false_content": "False content", "document_fraud": "Document fraud", "other": "Other"},
              "ar": {"voice_fraud": "احتيال صوتي", "impersonation": "انتحال شخصية", "payment_fraud": "احتيال مالي", "extortion": "ابتزاز", "false_content": "محتوى مضلل", "document_fraud": "تزوير مستندات", "other": "أخرى"}}
KINDS = {"en": {"audio": "Sound", "video": "Video", "image": "Picture", "text": "Text"}, "ar": {"audio": "صوت", "video": "فيديو", "image": "صورة", "text": "نص"}}
REPORT_STATUS = {"en": {"draft": "Draft", "released": "Released", "superseded": "Replaced"}, "ar": {"draft": "مسودة", "released": "معتمد", "superseded": "استُبدل"}}
OUTCOMES = {"en": {"manipulation_supported": "Evidence supports manipulation", "manipulation_not_supported": "Evidence does not support manipulation", "inconclusive": "Inconclusive, further material required", "specialist": "Referred to a specialist laboratory"},
            "ar": {"manipulation_supported": "الأدلة تدعم وجود تلاعب", "manipulation_not_supported": "الأدلة لا تدعم وجود تلاعب", "inconclusive": "غير حاسم ويلزم مواد إضافية", "specialist": "أُحيل إلى مختبر متخصص"}}
DECISIONS = {"en": {"confirmed": "Agrees with the result", "rejected": "Disagrees with the result", "inconclusive": "Cannot be decided", "needs_specialist": "Needs a specialist", "reason": "Reason recorded"},
             "ar": {"confirmed": "يوافق على النتيجة", "rejected": "لا يوافق على النتيجة", "inconclusive": "لا يمكن الحسم", "needs_specialist": "يحتاج إلى متخصص", "reason": "سُجل السبب"}}


@lru_cache
def _fonts() -> None:
    folder = Path(__file__).with_name("fonts")
    pdfmetrics.registerFont(TTFont("Plex", str(folder / "IBMPlexSansArabic-Regular.ttf")))
    pdfmetrics.registerFont(TTFont("PlexBold", str(folder / "IBMPlexSansArabic-SemiBold.ttf")))
    pdfmetrics.registerFontFamily("Plex", normal="Plex", bold="PlexBold", italic="Plex", boldItalic="PlexBold")


def _has_arabic(text: str) -> bool:
    return any("\u0600" <= c <= "\u06ff" for c in text)


LTR_RUNS = re.compile(r"(?<![\d.])(\d+:\d\d(?:\.\d)?[–-]\d+:\d\d(?:\.\d)?|-\d+(?:\.\d+)?)")


def shape(text: str, base: str) -> str:
    """Letters joined and put in visual order. Time ranges and negative numbers are pinned left to right, or Arabic lines would swap their ends."""
    pinned = LTR_RUNS.sub("\u200e\\1\u200e", text)
    return get_display(arabic_reshaper.reshape(pinned), base_dir=base).replace("\u200e", "")


def _wrap_visual(text: str, font: str, size: float, width: float, base: str) -> str:
    """Break into lines in logical order first, then shape and reorder each line, so Arabic wraps correctly."""
    lines = []
    for paragraph in str(text).split("\n"):
        current = ""
        for word in paragraph.split(" "):
            candidate = f"{current} {word}" if current else word
            if current and pdfmetrics.stringWidth(arabic_reshaper.reshape(candidate), font, size) > width:
                lines.append(current)
                current = word
            else:
                current = candidate
        lines.append(current)
    return "<br/>".join(escape(shape(line, base)) for line in lines)


class Builder:
    def __init__(self, snapshot: dict, released: bool):
        _fonts()
        self.lang, self.released = snapshot["language"], released
        self.data = snapshot | {"case": localise(snapshot["case"])} if self.lang == "ar" else snapshot
        self.t = AR if self.lang == "ar" else EN
        self.rtl = self.lang == "ar"
        self.flow: list = []
        self.section = 0

    def style(self, size=9.2, bold=False, colour=INK, rtl=None, before=0, after=2):
        rtl = self.rtl if rtl is None else rtl
        return ParagraphStyle("s", fontName="PlexBold" if bold else "Plex", fontSize=size, leading=size * 1.55, textColor=colour, alignment=TA_RIGHT if rtl else TA_LEFT,
                              spaceBefore=before, spaceAfter=after, wordWrap=None, splitLongWords=1)

    def p(self, text, width=WIDTH, **kw):
        text = str(text if text not in (None, "") else "–")
        rtl = self.rtl if not _has_arabic(text) or self.rtl else direction(text) == "rtl"
        style = self.style(**kw, rtl=rtl)
        if _has_arabic(text):
            return Paragraph(_wrap_visual(text, style.fontName, style.fontSize, width - 2, "R" if rtl else "L"), style)
        return Paragraph(escape(text).replace("\n", "<br/>"), style)

    def heading(self, key):
        self.section += 1
        self.flow.append(self.p(f"{self.section}. {self.t[key]}", size=13, bold=True, before=12, after=5))

    def sub(self, text):
        self.flow.append(self.p(text, size=10.2, bold=True, before=6, after=3))

    def table(self, rows, widths, header=True):
        widths = [w * WIDTH / sum(widths) for w in widths]
        if self.rtl:
            rows, widths = [list(reversed(r)) for r in rows], list(reversed(widths))
        cells = [[c if not isinstance(c, str | int | float | None) else self.p(c, width=w - 10, size=8.2, bold=header and i == 0, after=0) for c, w in zip(row, widths, strict=True)] for i, row in enumerate(rows)]
        style = [("VALIGN", (0, 0), (-1, -1), "TOP"), ("LINEBELOW", (0, 0), (-1, -1), 0.4, RULE), ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                 ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]
        if header:
            style.append(("BACKGROUND", (0, 0), (-1, 0), TINT))
        self.flow += [Table(cells, widths, repeatRows=1 if header else 0, style=TableStyle(style)), Spacer(1, 6)]

    def pairs(self, rows):
        self.table([[k, v] for k, v in rows], [1, 3], header=False)

    def runs(self):
        return [(e, r) for e in self.data["case"]["evidence"] for r in e["runs"]]

    def build(self) -> list:
        t, case, checks = self.t, self.data["case"], CHECKS[self.lang]
        self.flow += [self.p(t["title"], size=19, bold=True, after=5), self.p(f"{case['label']}  {case['title']}", size=11.5, colour=MUTED, after=8), self.p(t["caution"], size=8.8, colour=MUTED, after=4)]
        self.heading("s1")
        self.pairs([(t["case"], case["label"]), (t["ref"], case["reference"]), (t["cat"], CATEGORIES[self.lang].get(case["category"], case["category"])), (t["opened"], _day(case["created_at"])), (t["by"], case["created_by"]),
                    (t["members"], ", ".join(m["name"] for m in case["members"]))])
        self.heading("s2")
        self.pairs([(t["question"], case["question"]), (t["summary"], case["summary"])])
        self.heading("s3")
        for e in case["evidence"]:
            self.sub(f"{e['label']}  {e['name']}")
            self.pairs([(t["type"], f"{KINDS[self.lang][e['kind']]}, {e['mime']}"), (t["size"], f"{e['size']:,} B"), (t["received"], _time(e["received_at"])), (t["from"], e["received_from"]), (t["source"], t[e["source_type"]]), (t["sha"], _chunk(e["sha256"]))])
        self.flow.append(self.p(t["hash_note"], size=8.4, colour=MUTED))
        self.heading("s4")
        for e, r in self.runs():
            if r["check"] == "metadata" and r["result"]:
                self.sub(f"{e['label']}  {e['name']}")
                facts = r["result"]["data"].get("facts", [])
                self.flow.append(self.p(r["summary"], after=4))
                if facts:
                    self.pairs([(f["label"], f["value"][:240]) for f in facts])
        self.heading("s5")
        self.table([[t["file"], t["check"], t["status"], t["result"], t["model"]]] + [
            [f"{e['label']} / {r['label']}", checks[r["check"]], STATUS[self.lang][r["status"]], RESULTS[self.lang].get(r["interpretation"], "–"), _model(r)] for e, r in self.runs()], [1, 1.5, 1.2, 1.6, 3])
        self.heading("s6")
        self._findings()
        if case["facts"]:
            self.heading("sx")
            self.table([[t["result"], t["note"]]] + [[f["title"], f["detail"]] for f in case["facts"]], [2, 2])
        self.heading("s7")
        gaps = [(e, r) for e, r in self.runs() if r["status"] != "completed" or r["interpretation"] == "inconclusive"]
        if gaps:
            self.table([[t["file"], t["check"], t["status"], t["note"]]] + [
                [e["label"], checks[r["check"]], RESULTS[self.lang]["inconclusive"] if r["interpretation"] == "inconclusive" else STATUS[self.lang][r["status"]],
                 "\n".join(filter(None, [r["error"] or r["summary"], *(v["note"] for v in r["reviews"] if v["decision"] == "reason")]))] for e, r in gaps], [0.6, 1.3, 1.2, 4])
        else:
            self.flow.append(self.p(t["none"]))
        self.heading("s8")
        seen = {}
        for _, r in self.runs():
            if r["result"]:
                seen.setdefault(r["check"], r["result"])
        for check, result in seen.items():
            self.sub(checks[check])
            for item in result["limitations"]:
                self.flow.append(self.p(f"• {item}", after=1))
            c = result.get("calibration")
            if c:
                self.flow.append(self.p(f"{t['thresholds']}: {t['signal_at']} {c['signal_at']}, {t['clear_at']} {c['clear_at']}. {c['basis']}", size=8.4, colour=MUTED, before=2))
        self.heading("s9")
        reviews = [(e, r, v) for e, r in self.runs() for v in r["reviews"]]
        if reviews:
            self.table([[t["file"], t["check"], t["decision"], t["note"], t["examiner"]]] + [[e["label"], checks[r["check"]], DECISIONS[self.lang][v["decision"]], v["note"], f"{v['author']}\n{_time(v['at'])}"] for e, r, v in reviews], [0.6, 1.3, 1.5, 3, 1.6])
        else:
            self.flow.append(self.p(t["none"]))
        self.heading("s10")
        self.pairs([(t["outcome"], OUTCOMES[self.lang][case["outcome"]] if case["outcome"] else t["no_outcome"]), (t["note"], case["outcome_note"])])
        self.heading("s11")
        self.pairs([(t["prepared"], self.data["prepared_by"]), (t["released"], self.data.get("released_by") or t["not_released"]), (t["date"], _time(self.data.get("released_at") or self.data["created_at"]))])
        self.heading("s12")
        self.table([[t["version"].format(v=""), t["status"], t["prepared"], t["date"]]] + [[str(r["version"]), REPORT_STATUS[self.lang][r["status"]], r["prepared_by"], _time(r["created_at"])] for r in self.data["versions"]], [1, 1, 2, 2])
        self.heading("s13")
        self.table([["#", t["date"], t["person"], t["event"], t["entry"]]] + [[str(a["seq"]), _time(a["at"]), a["actor"], self._event(a), a["hash"][:16]] for a in self.data["audit"]], [0.5, 1.7, 1.3, 2, 1.8])
        return self.flow

    def _event(self, entry):
        about = [entry["file"], CHECKS[self.lang].get(entry["check"]) if entry["check"] else entry["detail"].get("name")]
        return ": ".join(filter(None, [ACTIONS[self.lang].get(entry["action"], entry["action"]), " ".join(filter(None, about))]))

    def _findings(self):
        t, found = self.t, False
        for e, r in self.runs():
            if r["status"] != "completed" or r["interpretation"] not in ("signals_found", "inconclusive"):
                continue
            found, result = True, r["result"]
            block = [self.p(f"{e['label']}  {CHECKS[self.lang][r['check']]}: {RESULTS[self.lang][r['interpretation']]}", size=10.2, bold=True, before=6, after=3), self.p(r["summary"], after=3)]
            marks = [x for x in result["refs"] if x["type"] != "whole_file"][:10]
            if marks:
                block.append(self.p("\n".join(f"{x['label']}" + (f"  ({t['score']} {x['score']})" if x.get("score") is not None else "") for x in marks), size=8.6, after=4))
            for warning in result["warnings"]:
                block.append(self.p(warning, size=8.6, colour=MUTED))
            pictures = []
            for x in result["refs"]:
                for key in ("artifact_id", "heatmap_id"):
                    path = self.data["pictures"].get(x.get(key) or "")
                    if path and len(pictures) < 6:
                        pictures.append(Image(str(store.artifact(path)), 26 * mm, 26 * mm))
            if pictures:
                block.append(Table([pictures], [28 * mm] * len(pictures), hAlign="RIGHT" if self.rtl else "LEFT"))
            self.flow.append(KeepTogether(block))
        self.flow.append(self.p(t["score_note"] if found else t["none"], size=8.4, colour=MUTED, before=4))


def _day(value):
    return (value or "")[:10]


def _time(value):
    return f"{value[:10]} {value[11:16]} UTC" if value else "–"


def _chunk(digest):
    return " ".join(digest[i:i + 16] for i in range(0, 64, 16))


def _model(run):
    """Every model that took part, each with the start of its weight file's hash."""
    record = run.get("detector") or {}
    lines = []
    for m in record.get("models") or []:
        weights = next((digest for name, digest in m["files"].items() if name.endswith((".safetensors", ".bin", ".onnx", ".ckpt", ".pt"))), "")
        lines.append(f"{m['name']} {m['version']}\n{weights[:16]}")
    return "\n".join(lines) or f"Aletheia {record.get('check_version', '')}".strip()


def render(snapshot: dict, released: bool) -> tuple[bytes, str]:
    builder, buffer = Builder(snapshot, released), io.BytesIO()
    label, t = snapshot["case"]["label"], builder.t

    class Numbered(canvas.Canvas):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            self.pages = []

        def showPage(self):
            self.pages.append(dict(self.__dict__))
            self._startPage()

        def save(self):
            for number, state in enumerate(self.pages, 1):
                self.__dict__.update(state)
                draw = lambda s: shape(s, "R" if builder.rtl else "L")
                self.setFillColor(MUTED)
                self.setFont("Plex", 7.6)
                self.drawString(18 * mm, 10 * mm, draw(f"{label}  {t['version'].format(v=snapshot['version'])}"))
                self.drawRightString(A4[0] - 18 * mm, 10 * mm, draw(t["page"].format(a=number, b=len(self.pages))))
                if not released:
                    self.setFont("PlexBold", 8)
                    self.setFillColor(colors.HexColor("#9a3412"))
                    self.drawCentredString(A4[0] / 2, A4[1] - 11 * mm, draw(t["draft"]))
                super().showPage()
            super().save()

    doc = SimpleDocTemplate(buffer, pagesize=A4, leftMargin=18 * mm - FRAME_PAD, rightMargin=18 * mm - FRAME_PAD, topMargin=17 * mm, bottomMargin=18 * mm, title=f"{label} v{snapshot['version']}", author="Aletheia", invariant=1)
    doc.build(builder.build(), canvasmaker=Numbered)
    data = buffer.getvalue()
    return data, hashlib.sha256(data).hexdigest()


def snapshot_hash(snapshot: dict) -> str:
    return hashlib.sha256(json.dumps(snapshot, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
