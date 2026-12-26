"""OCR engine adapters. Add an engine by writing an adapter and listing it here."""

from __future__ import annotations

from collections.abc import Callable

from .base import (
    Availability,
    Box,
    EngineUnavailable,
    OCREngine,
    OCRResult,
    UnsupportedLanguages,
)
from .easyocr_engine import EasyOCREngine
from .paddleocr_engine import PaddleOCREngine
from .tesseract_engine import TesseractEngine

ENGINES: dict[str, Callable[[], OCREngine]] = {
    "tesseract": TesseractEngine,
    "easyocr": EasyOCREngine,
    "paddleocr": PaddleOCREngine,
}

__all__ = [
    "ENGINES",
    "Availability",
    "Box",
    "EngineUnavailable",
    "OCREngine",
    "OCRResult",
    "UnsupportedLanguages",
]
