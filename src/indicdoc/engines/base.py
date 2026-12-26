"""The interface every OCR engine implements, and the types it returns."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

import numpy as np

Point = tuple[float, float]


@dataclass
class Box:
    """One detected piece of text. Granularity (word or line) depends on the engine."""

    x_min: float
    y_min: float
    x_max: float
    y_max: float
    text: str
    confidence: float | None = None  # 0 to 1, or None when the engine gives none
    polygon: list[Point] | None = None  # four corners, when the box is not axis-aligned

    @classmethod
    def from_polygon(cls, polygon: Any, text: str, confidence: float | None) -> Box:
        points = [(float(x), float(y)) for x, y in polygon]
        xs, ys = [p[0] for p in points], [p[1] for p in points]
        return cls(min(xs), min(ys), max(xs), max(ys), text, confidence, points)

    @property
    def corners(self) -> list[Point]:
        if self.polygon:
            return self.polygon
        return [(self.x_min, self.y_min), (self.x_max, self.y_min), (self.x_max, self.y_max), (self.x_min, self.y_max)]


@dataclass
class OCRResult:
    """Output of one engine run. ``latency_ms`` covers recognition, not model loading."""

    text: str
    boxes: list[Box] = field(default_factory=list)
    latency_ms: float = 0.0
    engine: str = ""
    preprocessing: str = "none"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Availability:
    available: bool
    reason: str = ""


class EngineUnavailable(RuntimeError):
    """The engine, or a model it needs, is not usable on this machine."""


class UnsupportedLanguages(ValueError):
    """The engine cannot read this combination of languages in one pass."""


class OCREngine(Protocol):
    """Engines take a BGR or grayscale image and ISO 639-1 codes: ``en``, ``hi``, ``kn``."""

    name: str

    def availability(self) -> Availability: ...

    def version(self) -> str: ...

    def warm_up(self, languages: list[str]) -> None:
        """Load models and run once, so the first timed page does not pay for start-up."""
        ...

    def model_files_mb(self, languages: list[str]) -> float | None:
        """Size on disk of the model files used, or None when it cannot be measured."""
        ...

    def run(self, image: np.ndarray, languages: list[str]) -> OCRResult: ...


def warm_up_image() -> np.ndarray:
    """A small page with text-like marks, enough to trigger detection and recognition."""
    import cv2

    image = np.full((160, 640, 3), 255, np.uint8)
    cv2.putText(image, "Warm up 123", (30, 100), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 4)
    return image


def as_bgr(image: np.ndarray) -> np.ndarray:
    return np.repeat(image[..., None], 3, axis=2) if image.ndim == 2 else image


def one_indic_script(languages: list[str], engine: str) -> str:
    """Return ``hi``, ``kn`` or ``en`` for engines that load one recogniser per script."""
    indic = [code for code in languages if code != "en"]
    if len(indic) > 1:
        raise UnsupportedLanguages(
            f"{engine} loads one script model at a time and cannot read Hindi and Kannada in "
            "the same pass. Choose English with one of them, or use Tesseract."
        )
    return indic[0] if indic else "en"
