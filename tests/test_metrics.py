import json
import random

import numpy as np
import pytest

from indicdoc import metrics


def reference_distance(a: list, b: list) -> int:
    """Textbook dynamic-programming edit distance, used to check the library."""
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        previous, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (x != y))
    return row[-1]


@pytest.mark.parametrize(
    ("reference", "hypothesis", "expected"),
    [
        ("kitten", "sitting", 3 / 6),
        ("same text", "same text", 0),
        ("abc", "", 1),
        ("ab", "abcdef", 2),  # extra text can push CER above 100%
        ("ಕನ್ನಡ", "ಕನ್ನಡ", 0),
        ("ಕನ್ನಡ", "ಕನ್ನ", 1 / 5),
        ("हिन्दी", "हिन्दि", 1 / 6),
    ],
)
def test_cer(reference, hypothesis, expected):
    assert metrics.cer(reference, hypothesis) == pytest.approx(expected)


def test_wer_counts_words_in_any_script():
    assert metrics.wer("the total is 500", "the total was 500") == pytest.approx(1 / 4)
    assert metrics.wer("कार्यालय रविवार को बंद", "कार्यालय रविवार बंद") == pytest.approx(1 / 4)


def test_distance_matches_textbook_algorithm():
    rng = random.Random(0)
    for _ in range(200):
        a = rng.choices("abc ಕನ್", k=rng.randint(0, 12))
        b = rng.choices("abc ಕನ್", k=rng.randint(0, 12))
        assert metrics.edit_distance(a, b) == reference_distance(a, b)


def test_normalisation():
    composed, decomposed = "\u0ccb", "\u0cc6\u0cc2\u0cd5"  # the same Kannada vowel sign, stored two ways
    assert composed != decomposed
    assert metrics.cer("ಕ" + composed, "ಕ" + decomposed) == 0
    assert metrics.normalise_text("  a \n\t b ") == "a b"
    assert metrics.normalise_text("Rs. 5/-", keep_punctuation=False) == "Rs 5"
    assert metrics.cer("a, b", "a b") > 0
    assert metrics.cer("a, b", "a b", keep_punctuation=False) == 0


def test_removing_punctuation_keeps_indic_vowel_signs():
    assert metrics.normalise_text("ನೀರು", keep_punctuation=False) == "ನೀರು"


def test_empty_reference():
    assert metrics.cer("", "") == 0
    assert metrics.cer("", "noise") == 1


def test_field_scoring():
    truth = {"total": "1234.50", "name": "Priya Rao", "phone": "12345 67890", "city": "Pune"}
    found = {"total": "₹1,234.50", "name": "priya  rao", "phone": "1234567890", "city": None}
    assert metrics.score_fields(truth, found) == {"total": True, "name": True, "phone": True, "city": False}
    assert not metrics.score_fields({"total": "1234.50"}, {"total": "71234.50"})["total"]


def test_box_correctness_uses_whole_words():
    page = "Total Amount 500.00\nThank you"
    assert metrics.box_is_correct("Total Amount", page)
    assert not metrics.box_is_correct("Total Amoun", page)
    assert not metrics.box_is_correct("", page)


def test_pooled_rate_and_intervals():
    edits, reference = np.array([1.0, 9.0]), np.array([10.0, 90.0])
    assert metrics.pooled_rate(edits, reference) == pytest.approx(0.1)
    low, high = metrics.bootstrap_interval(edits, reference)
    assert low == pytest.approx(0.1) and high == pytest.approx(0.1)
    change, low, high = metrics.paired_difference(np.array([1.0, 2, 3]), np.array([2.0, 3, 4]), np.full(3, 10.0))
    assert change == pytest.approx(-0.1) and high < 0


def test_published_summary_matches_csv():
    """The numbers in the summary must be recomputable from the raw rows."""
    import csv
    from pathlib import Path

    results = Path(__file__).resolve().parents[1] / "results"
    if not (results / "benchmark_summary.json").exists():
        pytest.skip("no benchmark results yet")
    summary = json.loads((results / "benchmark_summary.json").read_text(encoding="utf-8"))
    with open(results / "benchmark_results.csv", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert sum(entry["n"] for entry in summary["overall"]) == len(rows)
    for entry in summary["overall"]:
        group = [r for r in rows if (r["engine"], r["preprocessing"]) == (entry["engine"], entry["preprocessing"])]
        rate = 100 * sum(int(r["char_edits"]) for r in group) / sum(int(r["char_count"]) for r in group)
        assert entry["cer"] == pytest.approx(rate, abs=0.006)
        assert entry["latency_median_ms"] == round(np.median([float(r["latency_ms"]) for r in group]))
