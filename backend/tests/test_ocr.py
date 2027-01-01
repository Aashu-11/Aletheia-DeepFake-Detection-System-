"""Arabic read from a picture has to come out in reading order, with its numbers whole."""
from aletheia.checks import ocr

BOX, IBAN_BOX = [0, 0, 400, 40], [0, 60, 400, 100]


def test_the_arabic_reader_is_told_it_reads_arabic(monkeypatch):
    seen = {}
    monkeypatch.setattr("rapidocr.RapidOCR", lambda params: seen.update(params) or object())
    monkeypatch.setattr(ocr, "verify", lambda key: type("Spec", (), {"path": lambda self, name: name})())
    ocr._engine.cache_clear()
    ocr._engine("arabic")
    ocr._engine.cache_clear()
    assert str(seen["Rec.lang_type"].value) == "arabic"  # the library only reorders right-to-left text when it knows the language


def test_digits_lost_by_the_arabic_reader_come_back_from_the_other_reading():
    rows = ocr._choose([(BOX, "as 45,000 :a", 0.85)], [(BOX, "المبلغ: 45، درهم", 0.91)])
    assert [r[1] for r in rows] == ["المبلغ: 45,000 درهم"]


def test_a_doubtful_other_reading_does_not_change_a_number():
    rows = ocr._choose([(BOX, "as 45,000 :a", 0.55)], [(BOX, "المبلغ: 45 درهم", 0.91)])
    assert [r[1] for r in rows] == ["المبلغ: 45 درهم"]


def test_an_arabic_label_beside_an_account_number_is_kept():
    rows = ocr._choose([(IBAN_BOX, "AE07 0331 2345 6789 0123 456 :lJl", 0.94)], [(IBAN_BOX, "رقم الحساب: AE07 03312345 6789 0123 456", 0.91)])
    assert rows[0][1].startswith("رقم الحساب")


def test_a_reading_with_different_digits_does_not_replace_an_account_number():
    rows = ocr._choose([(IBAN_BOX, "AE07 0331 2345 6789 0123 456", 0.94)], [(IBAN_BOX, "رقم الحساب: AE07 0331 2345 6789 0123 45", 0.91)])
    assert rows[0][1] == "AE07 0331 2345 6789 0123 456"


def test_punctuation_before_an_amount_does_not_hide_it():
    from aletheia.entities import extract
    assert [e["value"] for e in extract("المبلغ ،45,000 درهم") if e["type"] == "amount"] == ["AED 45,000.00"]
    assert [e["value"] for e in extract("Amount:,45,000 AED") if e["type"] == "amount"] == ["AED 45,000.00"]
    assert [e["value"] for e in extract("AED 1.250,00 or 3,14 dirham") if e["type"] == "amount"] != ["AED 14.00"]
