"""Rule-based field extraction for invoices, forms and receipts.

The method is label-anchor search. Find the box holding a known label, then look
for the value in three places, in this order:

1. after the label in the same box (``Date: 03/07/2025``),
2. in the next boxes to the right on the same line (table rows),
3. in the box straight below (stacked layouts).

A candidate only counts if it matches the pattern expected for that field. Labels
are matched fuzzily, because OCR may misread a letter in the label itself. The
rules were written against a development set (seed 7), never the evaluation set.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from statistics import median

from rapidfuzz import fuzz

from .engines.base import Box

DATE = r"\d{1,2}\s?[/\-.]\s?\d{1,2}\s?[/\-.]\s?\d{4}"
AMOUNT = r"\d[\d,]*\s?\.\s?\d{2}(?!\d)"  # OCR often splits "2043 .00"
CODE = r"[A-Z0-9]+(?:\s?[/\-]\s?[A-Z0-9]+)+"
NAME = r"[^\W\d_][^\d:]*[^\W\d_]"
MIN_LABEL_SCORE = 82


@dataclass
class FieldValue:
    """An extracted value. Confidence is the lowest OCR confidence among the boxes used."""

    value: str | None
    confidence: float | None = None
    method: str = "not_found"


@dataclass
class Rule:
    labels: list[str]
    pattern: str
    last: bool = False  # take the last matching label on the page instead of the first
    same_box: bool = False  # only accept a value printed directly after the label


RULES: dict[str, dict[str, Rule]] = {
    "invoice": {
        "invoice_number": Rule(["invoice number", "invoice no", "invoice #"], CODE),
        "date": Rule(["invoice date", "date"], DATE),
        "tax_amount": Rule(["total tax", "igst"], AMOUNT),
        "total_amount": Rule(["grand total", "total amount", "total payable"], AMOUNT, last=True),
    },
    "form": {
        "name": Rule(["applicant name", "full name", "name"], NAME),
        "date_of_birth": Rule(["date of birth", "dob"], DATE),
        "phone": Rule(["mobile number", "phone no", "phone"], r"\d{5}\s?\d{5}"),
        "city": Rule(["city / town", "city"], NAME),
        "pincode": Rule(["pin code", "pincode"], r"\d{3}\s?\d{3}(?!\d)"),
    },
    "receipt": {
        "date": Rule(["date"], DATE),
        "total": Rule(["grand total", "net amount", "total"], AMOUNT, last=True),
        "item_count": Rule(["items:"], r"\d{1,2}(?!\d)", same_box=True),
    },
}
ALL_LABELS = sorted({label for rules in RULES.values() for rule in rules.values() for label in rule.labels})

TYPE_KEYWORDS = {
    "invoice": ["tax invoice", "invoice", "gstin"],
    "form": ["application form", "membership form", "registration form", "applicant"],
    "receipt": ["bill no", "visit again"],
}


def merge_segments(lines: list[list[Box]]) -> list[list[Box]]:
    """Join neighbouring words into cells, so word-level and line-level engines look alike.

    A gap wider than 1.1 times the text height separates two cells.
    """
    merged = []
    for line in lines:
        row: list[Box] = []
        for box in line:
            height = median([b.y_max - b.y_min for b in line])
            if row and box.x_min - row[-1].x_max < 1.1 * height:
                previous = row[-1]
                known = [c for c in (previous.confidence, box.confidence) if c is not None]
                row[-1] = Box(
                    min(previous.x_min, box.x_min),
                    min(previous.y_min, box.y_min),
                    max(previous.x_max, box.x_max),
                    max(previous.y_max, box.y_max),
                    f"{previous.text} {box.text}",
                    min(known) if known else None,
                )
            else:
                row.append(box)
        merged.append(row)
    return merged


def _label_end(text: str, label: str) -> int | None:
    """Return where the label ends if the text starts with it (allowing small misreads)."""
    head = text[: len(label) + 1].lower()
    for cut in (len(label), len(label) + 1, len(label) - 1):
        followed_by_letter = cut < len(text) and text[cut - 1].isalnum() and text[cut].isalpha()
        if not followed_by_letter and fuzz.ratio(head[:cut], label) >= MIN_LABEL_SCORE:
            return cut
    return None


def _match(pattern: str, text: str) -> str | None:
    found = re.search(pattern, text)
    return found.group().strip() if found else None


def _is_label(text: str) -> bool:
    return any(fuzz.ratio(text.lower().strip(" :"), label) >= MIN_LABEL_SCORE for label in ALL_LABELS)


def _is_table_header(row: list[Box]) -> bool:
    return any(box.text.lower().startswith("qty") or " qty" in box.text.lower() for box in row)


def _search(rows: list[list[Box]], label: str, rule: Rule) -> list[FieldValue]:
    pattern = rule.pattern
    results = []
    for r, row in enumerate(rows):
        if _is_table_header(row):
            continue  # a column heading such as "Total" is not a field label
        for c, box in enumerate(row):
            end = _label_end(box.text, label)
            if end is None:
                continue
            value = _match(pattern, box.text[end:].lstrip(" :.-#"))
            if value:
                results.append(FieldValue(value, box.confidence, "same_box"))
                continue
            if rule.same_box:
                continue
            right = [(other, "right") for other in row[c + 1 :]]
            below = [
                (other, "below")
                for next_row in rows[r + 1 : r + 3]
                for other in next_row
                if other.x_min < box.x_max and other.x_max > box.x_min
            ]
            for other, method in right + below:
                value = None if _is_label(other.text) else _match(pattern, other.text)
                if value:
                    known = [x for x in (box.confidence, other.confidence) if x is not None]
                    results.append(FieldValue(value, min(known) if known else None, method))
                    break
    return results


def _seller_name(rows: list[list[Box]]) -> FieldValue:
    """The first cell on the page with at least two words that is not the document title."""
    for row in rows[:4]:
        for box in row:
            is_title = fuzz.ratio(box.text.lower(), "tax invoice") >= MIN_LABEL_SCORE
            if not is_title and re.fullmatch(r"[^\W\d_]{2,}(\s[^\W\d_]{2,})+", box.text):
                return FieldValue(box.text, box.confidence, "first_prominent_line")
    return FieldValue(None)


def _count_items(rows: list[list[Box]]) -> FieldValue:
    """Count rows between the table header and the total that end in an amount."""
    inside, count = False, 0
    for row in rows:
        text = " ".join(box.text for box in row)
        if not inside:
            inside = fuzz.partial_ratio("qty price", text.lower()) >= MIN_LABEL_SCORE
        elif _label_end(text, "total") or _label_end(text, "grand total") or _label_end(text, "net amount"):
            break
        elif re.search(AMOUNT, text):
            count += 1
    return FieldValue(str(count), None, "row_count") if count else FieldValue(None)


def detect_document_type(text: str) -> str | None:
    """Guess the document type from keywords. Used by the demo, not by the benchmark."""
    lowered = text.lower()
    scores = {kind: sum(word in lowered for word in words) for kind, words in TYPE_KEYWORDS.items()}
    best = max(scores, key=lambda kind: scores[kind])
    return best if scores[best] else None


def extract_fields(lines: list[list[Box]], doc_type: str) -> dict[str, FieldValue]:
    """Extract all fields defined for a document type from reading-order lines."""
    rows = merge_segments(lines)
    output: dict[str, FieldValue] = {}
    if doc_type == "invoice":
        output["seller_name"] = _seller_name(rows)
    for name, rule in RULES.get(doc_type, {}).items():
        output[name] = FieldValue(None)
        for label in rule.labels:
            found = _search(rows, label, rule)
            if found:
                output[name] = found[-1] if rule.last else found[0]
                break
    if doc_type == "receipt" and output["item_count"].value is None:
        output["item_count"] = _count_items(rows)
    return output
