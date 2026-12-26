"""PaddleOCR 3.x with the mobile PP-OCR models. Optional dependency."""

from __future__ import annotations

import os
import time
from importlib import metadata, util
from pathlib import Path
from typing import Any

import numpy as np

from .base import Availability, Box, EngineUnavailable, OCRResult, as_bgr, one_indic_script, warm_up_image

DETECTOR = "PP-OCRv5_mobile_det"
# Kannada has no PP-OCRv5 recogniser, so it falls back to the older v3 model.
RECOGNISERS = {
    "en": "en_PP-OCRv5_mobile_rec",
    "hi": "devanagari_PP-OCRv5_mobile_rec",
    "kn": "ka_PP-OCRv3_mobile_rec",
}


class PaddleOCREngine:
    """One detector shared by all scripts, plus one recogniser per script.

    Models download on first use. Page-orientation, unwarping and line-orientation
    models are switched off so that all three engines do the same job: detect and
    recognise. Set ``PADDLE_PDX_MODEL_SOURCE`` to choose the download host.
    """

    name = "paddleocr"

    def __init__(self) -> None:
        self._pipelines: dict[str, Any] = {}

    def availability(self) -> Availability:
        for module in ("paddle", "paddleocr"):
            if util.find_spec(module) is None:
                return Availability(False, f"{module} is not installed (pip install -r requirements-paddle.txt)")
        return Availability(True)

    def version(self) -> str:
        return f"{metadata.version('paddleocr')} (paddlepaddle {metadata.version('paddlepaddle')})"

    def _pipeline(self, languages: list[str]) -> Any:
        script = one_indic_script(languages, "PaddleOCR")
        if script not in self._pipelines:
            os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
            try:
                from paddleocr import PaddleOCR

                self._pipelines[script] = PaddleOCR(
                    text_detection_model_name=DETECTOR,
                    text_recognition_model_name=RECOGNISERS[script],
                    use_doc_orientation_classify=False,
                    use_doc_unwarping=False,
                    use_textline_orientation=False,
                    device="gpu" if os.getenv("INDICDOC_GPU") == "1" else "cpu",
                )
            except Exception as error:
                raise EngineUnavailable(f"PaddleOCR could not load its models: {error}") from error
        return self._pipelines[script]

    def warm_up(self, languages: list[str]) -> None:
        self.run(warm_up_image(), languages)

    def model_files_mb(self, languages: list[str]) -> float | None:
        cache = Path(os.getenv("PADDLE_PDX_CACHE_HOME", str(Path.home() / ".paddlex"))) / "official_models"
        folders = [cache / DETECTOR, cache / RECOGNISERS[one_indic_script(languages, "PaddleOCR")]]
        if not all(f.is_dir() for f in folders):
            return None
        return sum(f.stat().st_size for folder in folders for f in folder.rglob("*") if f.is_file()) / 1e6

    def run(self, image: np.ndarray, languages: list[str]) -> OCRResult:
        pipeline = self._pipeline(languages)
        start = time.perf_counter()
        page = pipeline.predict(as_bgr(image))[0]
        latency = (time.perf_counter() - start) * 1000
        boxes = [
            Box.from_polygon(polygon, text, float(score))
            for polygon, text, score in zip(page["rec_polys"], page["rec_texts"], page["rec_scores"])
            if text.strip()
        ]
        return OCRResult(" ".join(b.text for b in boxes), boxes, latency, self.name)
