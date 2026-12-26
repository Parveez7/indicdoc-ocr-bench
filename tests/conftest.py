"""Shared fixtures. Tests run without any OCR engine installed."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from indicdoc.engines import Availability, Box, OCRResult, UnsupportedLanguages  # noqa: E402


class FakeEngine:
    """Returns the same small receipt for any image."""

    name = "fake"

    def __init__(self, available: bool = True) -> None:
        self.available = available
        self.warm_ups = 0
        self.seen_shapes: list[tuple[int, ...]] = []

    def availability(self) -> Availability:
        return Availability(self.available, "" if self.available else "not installed")

    def version(self) -> str:
        return "1.0"

    def warm_up(self, languages: list[str]) -> None:
        self.warm_ups += 1

    def model_files_mb(self, languages: list[str]) -> float | None:
        return None

    def run(self, image: np.ndarray, languages: list[str]) -> OCRResult:
        if {"hi", "kn"} <= set(languages):
            raise UnsupportedLanguages("one script at a time")
        self.seen_shapes.append(image.shape)
        boxes = [
            Box(300, 60, 380, 80, "1958.00", 0.8),
            Box(20, 60, 90, 80, "TOTAL", 0.9),
            Box(20, 20, 160, 40, "Bill No: 7", 0.95),
        ]
        return OCRResult("", boxes, 12.0, self.name)


@pytest.fixture
def fake_engine() -> FakeEngine:
    return FakeEngine()
