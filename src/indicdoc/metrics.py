"""Accuracy metrics: CER, WER, field exact match, confidence, and bootstrap intervals."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from rapidfuzz.distance import Levenshtein


def normalise_text(text: str, keep_punctuation: bool = True) -> str:
    """NFC, then collapse whitespace. Optionally drop punctuation and symbols.

    NFC matters for Indic text: some letters can be stored as one code point or as
    a base letter plus a sign, and both look the same on the page.
    """
    text = unicodedata.normalize("NFC", text)
    if not keep_punctuation:
        text = "".join(" " if unicodedata.category(c)[0] in "PS" else c for c in text)
    return " ".join(text.split())


@dataclass
class ErrorCount:
    """Edits and reference length. Kept separate so that pages can be pooled correctly."""

    edits: int
    reference: int

    @property
    def rate(self) -> float:
        if self.reference == 0:
            return 0.0 if self.edits == 0 else 1.0
        return self.edits / self.reference


def edit_distance(reference: Sequence, hypothesis: Sequence) -> int:
    """Fewest insertions, deletions and substitutions turning one sequence into the other."""
    return Levenshtein.distance(reference, hypothesis)


def char_errors(reference: str, hypothesis: str, keep_punctuation: bool = True) -> ErrorCount:
    ref = normalise_text(reference, keep_punctuation)
    return ErrorCount(edit_distance(ref, normalise_text(hypothesis, keep_punctuation)), len(ref))


def word_errors(reference: str, hypothesis: str) -> ErrorCount:
    ref = normalise_text(reference).split()
    return ErrorCount(edit_distance(ref, normalise_text(hypothesis).split()), len(ref))


def cer(reference: str, hypothesis: str, keep_punctuation: bool = True) -> float:
    """Character error rate as a fraction. It can exceed 1 when the output has extra text."""
    return char_errors(reference, hypothesis, keep_punctuation).rate


def wer(reference: str, hypothesis: str) -> float:
    return word_errors(reference, hypothesis).rate


AMOUNT_FIELDS = {"total_amount", "tax_amount", "total"}
CODE_FIELDS = {"invoice_number", "phone", "pincode", "date", "date_of_birth", "item_count"}


def normalise_field(name: str, value: str | None) -> str:
    """Normalise a field before exact comparison.

    Amounts keep digits and the decimal point. Codes and dates lose all spaces and
    use upper case. Everything else is trimmed and compared case-insensitively.
    """
    if value is None:
        return ""
    value = unicodedata.normalize("NFC", value)
    if name in AMOUNT_FIELDS:
        digits = re.sub(r"[^\d.]", "", value).strip(".")
        return f"{float(digits):.2f}" if re.fullmatch(r"\d+(\.\d+)?", digits) else digits
    if name in CODE_FIELDS:
        return re.sub(r"\s+", "", value).upper()
    return " ".join(value.split()).casefold()


def score_fields(truth: dict[str, str], predicted: dict[str, str | None]) -> dict[str, bool]:
    """Exact match per ground-truth field. A field that was not found counts as wrong."""
    return {
        name: normalise_field(name, predicted.get(name)) == normalise_field(name, value)
        for name, value in truth.items()
    }


def box_is_correct(box_text: str, reference: str) -> bool:
    """True when every word in the box appears, in order and unbroken, in the page text.

    This needs no box-level ground truth, so it also works on warped photos. It is
    lenient: a wrong word that happens to exist elsewhere on the page counts as right.
    """
    text = normalise_text(box_text)
    return bool(text) and f" {text} " in f" {normalise_text(reference)} "


def pooled_rate(edits: np.ndarray, reference: np.ndarray) -> float:
    """Total edits over total reference length, so long pages weigh more than short ones."""
    return float(edits.sum() / reference.sum())


def bootstrap_interval(
    edits: np.ndarray, reference: np.ndarray, samples: int = 2000, seed: int = 0
) -> tuple[float, float]:
    """95% interval for a pooled rate, by resampling pages with replacement."""
    picks = np.random.default_rng(seed).integers(0, len(edits), (samples, len(edits)))
    rates = edits[picks].sum(axis=1) / reference[picks].sum(axis=1)
    return float(np.percentile(rates, 2.5)), float(np.percentile(rates, 97.5))


def paired_difference(
    edits: np.ndarray, baseline_edits: np.ndarray, reference: np.ndarray, samples: int = 2000, seed: int = 0
) -> tuple[float, float, float]:
    """Change in pooled rate against a baseline on the same pages, with a 95% interval.

    Pairing removes page difficulty from the comparison, so small consistent changes
    are visible even with few pages. Negative means fewer errors than the baseline.
    """
    change = edits - baseline_edits
    low, high = bootstrap_interval(change, reference, samples, seed)
    return pooled_rate(change, reference), low, high
