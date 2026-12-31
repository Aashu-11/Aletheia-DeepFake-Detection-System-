"""Details pulled from Arabic and English messages, and how files are compared."""
from aletheia import facts
from aletheia.entities import extract, iban_ok


def values(text, kind):
    return [e["value"] for e in extract(text) if e["type"] == kind]


def test_same_amount_in_either_language():
    assert values("Please send AED 48,000 now", "amount") == values("ارسل ٤٨٬٠٠٠ درهم الآن", "amount") == ["AED 48,000.00"]
    assert values("48 ألف درهم", "amount") == ["AED 48,000.00"]


def test_local_and_international_numbers_match():
    assert values("Call 050 123 4567", "phone") == values("Call +971 50 123 4567", "phone") == ["+971501234567"]


def test_iban_checksum():
    assert iban_ok("AE07 0331 2345 6789 0123 456")
    assert not iban_ok("AE07 0331 2345 6789 0123 457")


def test_offsets_point_at_the_quoted_text():
    text = "عاجل: حوّل ٤٨٬٠٠٠ درهم إلى AE070331234567890123456"
    for entity in extract(text):
        assert text[entity["start"]:entity["end"]] == entity["text"]


def _source(label, text):
    return {"evidence": label, "run": f"{label}-R1", "entities": [e | {"ref": f"N{i}"} for i, e in enumerate(extract(text))]}


def test_differences_are_stated_without_a_verdict():
    found = facts.compare([_source("E1", "Send AED 48,000"), _source("E2", "Paid AED 45,000")])
    assert [f["type"] for f in found] == ["difference"]
    assert "fake" not in (found[0]["title"] + found[0]["detail"]).lower()
    assert facts.compare([_source("E1", "Send AED 48,000"), _source("E2", "Paid AED 48,000")])[0]["type"] == "match"


def test_one_difference_is_stated_once_for_all_files():
    found = facts.compare([_source("E1", "Send AED 48,000"), _source("E2", "Paid AED 45,000"), _source("E3", "حوّل ٤٨٬٠٠٠ درهم")])
    assert [f["title"] for f in found if f["type"] == "difference"] == ["E1 and E3 say AED 48,000.00, E2 says AED 45,000.00"]


def test_same_account_is_matched_across_files():
    found = facts.compare([_source("E1", "to AE07 0331 2345 6789 0123 456"), _source("E2", "حوّل إلى AE070331234567890123456")])
    assert "Bank account" in found[0]["title"]
