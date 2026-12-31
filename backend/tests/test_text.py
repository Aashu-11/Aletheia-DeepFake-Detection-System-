"""Details pulled from Arabic and English messages, and how files are compared."""
from aletheia import facts
from aletheia.checks.ocr import _around, _join, _order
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


def _words(*placed):
    return _join(_order([([x, 0, x + 10 * len(word), 20], word, 0.9) for x, word in placed]))[0]


def test_account_read_word_by_word_from_a_picture_is_found():
    text = _words((0, "AE07"), (48, "0331"), (96, "2345"), (144, "6789"), (192, "0123"), (240, "456"))
    assert values(text, "iban") == ["AE070331234567890123456"]


def test_separate_columns_are_not_joined_into_one_account():
    text = _words((0, "AE070331234567890123456"), (400, "4500"))
    assert values(text, "iban") == ["AE070331234567890123456"]


def test_the_box_covers_every_word_of_an_amount():
    text, lines = _join(_order([([0, 0, 40, 20], "AED", 0.9), ([46, 0, 130, 20], "45,000.00", 0.9), ([0, 40, 60, 60], "Completed", 0.9)]))
    amount = next(e for e in extract(text) if e["type"] == "amount")
    assert _around(lines, amount["start"], amount["end"]) == [0, 0, 130, 20]
