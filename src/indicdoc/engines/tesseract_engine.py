"""Tesseract 4/5 (LSTM) through pytesseract."""

from __future__ import annotations

import os
import time
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np

from .base import Availability, Box, EngineUnavailable, OCRResult, warm_up_image

LANGUAGE_PACKS = {"en": "eng", "hi": "hin", "kn": "kan"}


@contextmanager
def thread_limit(threads: int | None) -> Iterator[None]:
    """Limit OpenMP threads for programs started inside the block."""
    if threads is None:
        yield
        return
    before = os.environ.get("OMP_THREAD_LIMIT")
    os.environ["OMP_THREAD_LIMIT"] = str(threads)
    try:
        yield
    finally:
        if before is None:
            del os.environ["OMP_THREAD_LIMIT"]
        else:
            os.environ["OMP_THREAD_LIMIT"] = before


class TesseractEngine:
    """Runs with Tesseract's defaults (automatic page segmentation, psm 3).

    Latency includes starting the ``tesseract`` process, because pytesseract starts
    one per page and a real deployment through pytesseract would pay for it too.

    The benchmark leaves ``threads`` unset, which is Tesseract's default. A server should
    set it to 1: when other work keeps the CPU busy, Tesseract's threads wait for each
    other, and a page that takes 0.3 s with one thread can take longer than 25 s with four.
    """

    name = "tesseract"

    def __init__(self, config: str = "", threads: int | None = None, timeout_seconds: float = 0) -> None:
        self.config = config
        self.threads = threads
        self.timeout_seconds = timeout_seconds  # 0 means no limit
        self._warned: set[str] = set()

    def availability(self) -> Availability:
        try:
            import pytesseract

            pytesseract.get_tesseract_version()
        except ImportError:
            return Availability(False, "pytesseract is not installed")
        except Exception:  # pytesseract raises its own error, or SystemExit on odd versions
            return Availability(False, "The tesseract program is not installed or not on PATH")
        return Availability(True)

    def version(self) -> str:
        import pytesseract

        return str(pytesseract.get_tesseract_version())

    def installed_packs(self) -> list[str]:
        import pytesseract

        return sorted(pytesseract.get_languages())

    def _language_argument(self, languages: list[str]) -> str:
        installed = set(self.installed_packs())
        wanted = [LANGUAGE_PACKS[code] for code in languages]
        for pack in wanted:
            if pack not in installed and pack not in self._warned:
                self._warned.add(pack)
                warnings.warn(
                    f"Tesseract language pack '{pack}' is missing; that script will be misread.", stacklevel=2
                )
        present = [pack for pack in wanted if pack in installed]
        if not present:
            raise EngineUnavailable(f"No Tesseract language pack installed for {languages}")
        return "+".join(present)

    def warm_up(self, languages: list[str]) -> None:
        self.run(warm_up_image(), languages)

    def model_files_mb(self, languages: list[str]) -> float | None:
        import subprocess

        output = subprocess.run(["tesseract", "--list-langs"], capture_output=True, text=True, check=False).stdout
        if '"' not in output:
            return None
        folder = Path(output.split('"')[1])
        files = [folder / f"{LANGUAGE_PACKS[code]}.traineddata" for code in languages]
        if not all(f.exists() for f in files):
            return None
        return sum(f.stat().st_size for f in files) / 1e6

    def run(self, image: np.ndarray, languages: list[str]) -> OCRResult:
        import pytesseract

        packs = self._language_argument(languages)
        rgb = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        start = time.perf_counter()
        try:
            with thread_limit(self.threads):
                data = pytesseract.image_to_data(
                    rgb,
                    lang=packs,
                    config=self.config,
                    output_type=pytesseract.Output.DICT,
                    timeout=self.timeout_seconds,
                )
        except RuntimeError as error:
            if "timeout" not in str(error).lower():
                raise
            raise EngineUnavailable("Tesseract took too long on this page. Try again or use a smaller image.") from None
        latency = (time.perf_counter() - start) * 1000
        boxes = []
        for i, text in enumerate(data["text"]):
            confidence = float(data["conf"][i])
            if not text.strip() or confidence < 0:
                continue
            x, y, w, h = (data[key][i] for key in ("left", "top", "width", "height"))
            boxes.append(Box(x, y, x + w, y + h, text.strip(), confidence / 100))
        return OCRResult(" ".join(b.text for b in boxes), boxes, latency, self.name)
