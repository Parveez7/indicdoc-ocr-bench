"""One page through the whole system: preprocess, recognise, order, map boxes back."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .engines.base import Box, OCREngine
from .preprocessing import box_to_original, estimate_skew, preprocess
from .reading_order import group_lines, lines_to_text


@dataclass
class PageResult:
    """Boxes are in original image coordinates, grouped into reading-order lines."""

    text: str
    lines: list[list[Box]]
    engine: str
    preprocessing: str
    preprocess_ms: float
    ocr_ms: float

    @property
    def latency_ms(self) -> float:
        return self.preprocess_ms + self.ocr_ms

    @property
    def boxes(self) -> list[Box]:
        return [box for line in self.lines for box in line]


def run_page(engine: OCREngine, image: np.ndarray, languages: list[str], preprocessing: str = "none") -> PageResult:
    """Latency covers preprocessing and OCR. Ordering takes a few milliseconds and is not counted."""
    start = time.perf_counter()
    processed, matrix = preprocess(image, preprocessing)
    preprocess_ms = (time.perf_counter() - start) * 1000
    result = engine.run(processed, languages)
    lines = group_lines(result.boxes, estimate_skew(processed))
    return PageResult(
        text=lines_to_text(lines),
        lines=[[box_to_original(box, matrix) for box in line] for line in lines],
        engine=engine.name,
        preprocessing=preprocessing,
        preprocess_ms=preprocess_ms,
        ocr_ms=result.latency_ms,
    )
