"""EasyOCR: CRAFT text detector plus a CRNN recogniser per script."""

from __future__ import annotations

import os
import time
import warnings
from importlib import metadata, util
from pathlib import Path
from typing import Any

import numpy as np

from .base import Availability, Box, OCRResult, one_indic_script, warm_up_image

RECOGNISER_FILES = {"en": "english_g2.pth", "hi": "devanagari.pth", "kn": "kannada.pth"}
DETECTOR_FILE = "craft_mlt_25k.pth"


class EasyOCREngine:
    """CPU by default. Set ``INDICDOC_GPU=1`` to use a GPU when one is available."""

    name = "easyocr"

    def __init__(self) -> None:
        self._readers: dict[str, Any] = {}

    def availability(self) -> Availability:
        if util.find_spec("easyocr") is None:
            return Availability(False, "easyocr is not installed (pip install easyocr)")
        return Availability(True)

    def version(self) -> str:
        return metadata.version("easyocr")

    def _reader(self, languages: list[str]) -> Any:
        script = one_indic_script(languages, "EasyOCR")
        if script not in self._readers:
            import easyocr

            codes = ["en"] if script == "en" else [script, "en"]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self._readers[script] = easyocr.Reader(codes, gpu=os.getenv("INDICDOC_GPU") == "1", verbose=False)
        return self._readers[script]

    def warm_up(self, languages: list[str]) -> None:
        self.run(warm_up_image(), languages)

    def model_files_mb(self, languages: list[str]) -> float | None:
        folder = Path(os.getenv("EASYOCR_MODULE_PATH", str(Path.home() / ".EasyOCR"))) / "model"
        files = [folder / DETECTOR_FILE, folder / RECOGNISER_FILES[one_indic_script(languages, "EasyOCR")]]
        return sum(f.stat().st_size for f in files) / 1e6 if all(f.exists() for f in files) else None

    def run(self, image: np.ndarray, languages: list[str]) -> OCRResult:
        reader = self._reader(languages)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            start = time.perf_counter()
            detections = reader.readtext(image)
            latency = (time.perf_counter() - start) * 1000
        boxes = [Box.from_polygon(polygon, text, float(conf)) for polygon, text, conf in detections if text.strip()]
        return OCRResult(" ".join(b.text for b in boxes), boxes, latency, self.name)
