"""Pulls facts out of messages. Deliberately does not guess whether a text was written by AI."""
from ..entities import direction, extract
from ..routing import decode_text
from ..schema import CheckResult, Ref
from ..config import get_settings
from .base import Context

LIMITATIONS = [
    "Found by fixed rules in Arabic and English. Unusual spellings and other languages can be missed.",
    "Aletheia does not judge whether a message was written by AI. No reliable test exists for short messages.",
]
LABELS = {"amount": "Amount", "iban": "Bank account (IBAN)", "phone": "Phone number", "email": "Email address", "link": "Link", "reference": "Reference number",
          "date": "Date", "time": "Time", "pressure": "Wording"}


def entity_refs(text: str, prefix: str = "S", limit: int = 80) -> tuple[list[Ref], list[dict]]:
    refs, entities = [], []
    for i, e in enumerate(extract(text)[:limit], 1):
        label = f"{LABELS[e['type']]}: {e['value']}"
        refs.append(Ref(id=f"{prefix}{i}", type="text_span", label=label, char_start=e["start"], char_end=e["end"], text=e["text"][:200]))
        entities.append(e | {"ref": refs[-1].id})
    return refs, entities


def counted(entities: list[dict]) -> str:
    pressure = sorted({e["value"].lower() for e in entities if e["type"] == "pressure"})
    details = len({(e["type"], e["value"]) for e in entities if e["type"] != "pressure"})
    parts = [f"{details} detail{'s' if details != 1 else ''} to follow up" if details else "No amounts, accounts or contacts"]
    if pressure:
        parts.append(f"wording that shows {', '.join(pressure)}")
    return "; ".join(parts) + "."


def run(ctx: Context) -> CheckResult:
    text = (decode_text(ctx.path.read_bytes()) or "").replace("\r\n", "\n")
    limit, warnings = get_settings().max_text_chars, []
    if len(text) > limit:
        text = text[:limit]
        warnings.append(f"Only the first {limit:,} characters were read.")
    refs, entities = entity_refs(text)
    return CheckResult(interpretation="informational", summary=counted(entities), scope=f"{len(text):,} characters", refs=refs, limitations=LIMITATIONS, warnings=warnings,
                       data={"text": text, "direction": direction(text), "entities": entities})
