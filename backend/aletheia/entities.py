"""Finds amounts, accounts, phones, links and pressure wording in Arabic and English text. Rules only, no model."""
import re
import unicodedata
from dataclasses import asdict, dataclass

DIGITS = {ord(a): str(i % 10) for i, a in enumerate("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹")} | {ord("٫"): ".", ord("٬"): ",", ord("،"): ","}
CURRENCY = {"aed": "AED", "dhs": "AED", "dh": "AED", "dirham": "AED", "dirhams": "AED", "د.إ": "AED", "درهم": "AED", "دراهم": "AED", "درهما": "AED",
            "usd": "USD", "$": "USD", "us$": "USD", "dollars": "USD", "dollar": "USD", "دولار": "USD", "sar": "SAR", "ريال": "SAR", "eur": "EUR", "€": "EUR",
            "gbp": "GBP", "£": "GBP", "inr": "INR", "₹": "INR", "usdt": "USDT", "btc": "BTC"}
SCALES = {"k": 1e3, "thousand": 1e3, "ألف": 1e3, "الف": 1e3, "آلاف": 1e3, "million": 1e6, "m": 1e6, "مليون": 1e6}
_CUR = "|".join(sorted((re.escape(c) for c in CURRENCY), key=len, reverse=True))
_SCALE = "|".join(sorted(SCALES, key=len, reverse=True))
_NUM = r"\d{1,3}(?:,\d{3})+(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?"
PATTERNS = {
    "amount": re.compile(rf"(?<!\w)(?<!\d[.,])(?:(?P<c1>{_CUR})\s*(?P<n1>{_NUM})(?:\s*(?P<s1>{_SCALE})\b)?|(?P<n2>{_NUM})\s*(?P<s2>{_SCALE})?\s*(?P<c2>{_CUR}))(?!\w)", re.I),
    "iban": re.compile(r"\b[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]{4}){3,7}(?:[ ]?[A-Z0-9]{1,3})?\b"),
    "phone": re.compile(r"(?<![\w+])(?:\+|00)\d{1,3}[\s-]?\d{1,3}(?:[\s-]?\d{2,4}){2,3}(?!\d)|(?<!\d)05\d[\s-]?\d{3}[\s-]?\d{4}(?!\d)"),
    "email": re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b"),
    "link": re.compile(r"\b(?:https?://|www\.)[^\s<>\"']+|\b[\w-]+\.(?:com|net|org|ae|info|xyz|top|online|site|shop|link|click|io|me|cc)(?:/[^\s<>\"']*)?\b", re.I),
    "reference": re.compile(r"\b(?:ref(?:erence)?|transaction(?: id)?|txn|trn|رقم العملية|المرجع)\s*(?:no|number|id)?[.:#\s]*(?P<v>[A-Z0-9-]*\d[A-Z0-9-]{4,})", re.I),
    "date": re.compile(r"\b\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}\b|\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{4}\b", re.I),
    "time": re.compile(r"\b(?:[01]?\d|2[0-3]):[0-5]\d(?::[0-5]\d)?(?:\s?[ap]m)?\b", re.I),
}
PRESSURE = {
    "Urgency": r"urgent(?:ly)?|immediately|right now|as soon as possible|asap|before \d+ ?(?:am|pm|o'clock)|within the hour|today only|عاجل|فور[اً]*|الآن|بسرعة|ضروري",
    "Secrecy": r"don'?t tell|do not tell|keep (?:this|it) (?:secret|private|between us)|confidential|لا تخبر|سر[يّ]*|بيننا",
    "Payment request": r"transfer|send (?:the )?(?:money|funds|payment)|gift cards?|wire|حو[ّ]?ل|تحويل|ارسل المبلغ|أرسل المبلغ|ادفع",
    "New or changed number": r"new number|changed my number|lost my phone|رقمي الجديد|غيرت رقمي|ضاع هاتفي",
    "Code or password request": r"\botp\b|verification code|one[- ]time (?:code|password)|\bcvv\b|\bpin\b|رمز التحقق|الرمز السري|كلمة المرور",
}


@dataclass(frozen=True)
class Entity:
    type: str
    text: str
    value: str
    start: int
    end: int
    valid: bool | None = None


def normalise(text: str) -> str:
    """Same length as the input, so offsets stay valid."""
    return text.translate(DIGITS)


def iban_ok(value: str) -> bool:
    compact = value.replace(" ", "")
    if not 15 <= len(compact) <= 34 or compact.startswith("AE") and len(compact) != 23:
        return False
    return int("".join(str(int(c, 36)) for c in compact[4:] + compact[:4])) % 97 == 1


def _amount(match: re.Match) -> str:
    number = float((match["n1"] or match["n2"]).replace(",", ""))
    scale = (match["s1"] or match["s2"] or "").lower()
    number *= SCALES.get(scale, 1)
    return f"{CURRENCY[(match['c1'] or match['c2']).lower()]} {number:,.2f}"


def extract(text: str) -> list[dict]:
    flat = normalise(text)
    found: list[Entity] = []
    for kind in ("iban", "email", "link", "reference", "amount", "date", "phone", "time"):
        for match in PATTERNS[kind].finditer(flat):
            start, end = match.span("v") if kind == "reference" else match.span()
            if any(start < e.end and end > e.start for e in found):
                continue
            raw, valid = flat[start:end], None
            value = raw.strip().rstrip(".,;")
            if kind == "amount":
                value = _amount(match)
            elif kind == "iban":
                value, valid = value.replace(" ", ""), iban_ok(value)
            elif kind == "phone":
                value = re.sub(r"[^\d+]", "", value)
                value = "+" + value[2:] if value.startswith("00") else "+971" + value[1:] if value.startswith("05") else value
            elif kind in ("email", "link"):
                value = value.lower()
            found.append(Entity(kind, text[start:end], value, start, end, valid))
    for label, pattern in PRESSURE.items():
        for match in re.finditer(rf"(?<!\w)(?:{pattern})(?!\w)", flat, re.I):
            found.append(Entity("pressure", text[match.start():match.end()], label, match.start(), match.end()))
    return [asdict(e) for e in sorted(found, key=lambda e: e.start)]


def direction(text: str) -> str:
    arabic = sum(unicodedata.bidirectional(c) in ("R", "AL") for c in text)
    latin = sum(unicodedata.bidirectional(c) == "L" for c in text)
    return "rtl" if arabic > latin else "ltr"
