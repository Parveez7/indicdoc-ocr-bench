import random

import pytest

from indicdoc.engines import Box
from indicdoc.fields import detect_document_type, extract_fields
from indicdoc.metrics import score_fields
from indicdoc.reading_order import group_lines
from indicdoc.synth import render


def cells(*rows: list[tuple[int, str]]) -> list[list[Box]]:
    """Build lines from (x, text) pairs, one row every 50 pixels."""
    return [[Box(x, r * 50, x + 12 * len(t), r * 50 + 24, t, 0.9) for x, t in row] for r, row in enumerate(rows)]


def values(lines, kind):
    return {name: field.value for name, field in extract_fields(lines, kind).items()}


def test_value_in_same_box_right_and_below():
    assert values(cells([(0, "City: Pune")]), "form")["city"] == "Pune"
    assert values(cells([(0, "City")], [(0, "Pune")]), "form")["city"] == "Pune"
    assert values(cells([(0, "City"), (400, "Pune")]), "form")["city"] == "Pune"


def test_stacked_labels_do_not_return_the_neighbouring_label():
    lines = cells([(0, "Full Name"), (500, "Date of Birth")], [(0, "Usha Iyer"), (500, "02/10/1993")])
    found = values(lines, "form")
    assert found["name"] == "Usha Iyer" and found["date_of_birth"] == "02/10/1993"


def test_word_level_boxes_are_joined():
    words = [
        Box(0, 0, 60, 24, "Invoice", 0.9),
        Box(68, 0, 95, 24, "No:", 0.7),
        Box(103, 0, 260, 24, "INV-2026-0042", 0.8),
    ]
    found = extract_fields([words], "invoice")["invoice_number"]
    assert found.value == "INV-2026-0042"
    assert found.confidence == 0.7, "confidence is the weakest word used"


def test_misread_label_is_still_found():
    assert values(cells([(0, "lnvoice Date: 03/07/2025")]), "invoice")["date"] == "03/07/2025"


def test_receipt_header_is_not_the_total():
    lines = cells(
        [(0, "Item"), (300, "Qty"), (450, "Price"), (600, "Total")],
        [(0, "Bread"), (300, "1"), (450, "57.00"), (600, "57.00")],
        [(0, "Milk 500ml"), (300, "2"), (450, "30.00"), (600, "60.00")],
        [(0, "TOTAL"), (600, "117 .00")],
    )
    found = values(lines, "receipt")
    assert found["total"] == "117 .00"
    assert found["item_count"] == "2"


def test_missing_fields_are_reported_as_missing():
    found = extract_fields(cells([(0, "nothing useful here")]), "invoice")
    assert found["total_amount"].value is None and found["total_amount"].method == "not_found"


def test_document_type_detection():
    assert detect_document_type("TAX INVOICE\nGSTIN: 00") == "invoice"
    assert detect_document_type("Bill No: 4") == "receipt"
    assert detect_document_type("Library rules") is None


@pytest.mark.parametrize("kind", ["invoice", "form", "receipt"])
def test_rules_read_perfect_text(kind):
    """With no OCR errors the rules should find every field in every layout."""
    render.check_text_shaping()
    for seed in range(12):
        document = getattr(render, f"render_{kind}")(random.Random(seed))
        lines = group_lines([Box(*item.box, item.text) for item in document.items])
        scores = score_fields(document.fields, values(lines, kind))
        assert all(scores.values()), (seed, scores)
