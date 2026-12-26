"""FastAPI backend for the demo. Uploads are processed in memory and never saved.

uvicorn app.main:app --port 8000
"""

from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path
from threading import Lock
from typing import Annotated, Any

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from indicdoc import __version__  # noqa: E402
from indicdoc.engines import ENGINES, EngineUnavailable, OCREngine, UnsupportedLanguages  # noqa: E402
from indicdoc.engines.tesseract_engine import TesseractEngine  # noqa: E402
from indicdoc.fields import RULES, detect_document_type, extract_fields  # noqa: E402
from indicdoc.pipeline import run_page  # noqa: E402
from indicdoc.preprocessing import PIPELINES  # noqa: E402

MAX_BYTES = 10 * 1024 * 1024
MAX_SIDE = 3000
MAX_PIXELS = 60_000_000
FORMATS = {"PNG", "JPEG", "WEBP"}
LANGUAGES = {"en", "hi", "kn"}


def decode_image(data: bytes) -> tuple[np.ndarray, str | None]:
    """Validate and decode an upload. Returns the image and a note if it was shrunk."""
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "The image is larger than 10 MB. Upload a smaller file.")
    try:
        # Read the header first, so a tiny file that expands to a huge image is refused early.
        with Image.open(io.BytesIO(data)) as header:
            kind, (width, height) = header.format, header.size
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise HTTPException(415, "This file is not a readable image. Upload a PNG, JPG or WebP.") from None
    if kind not in FORMATS:
        raise HTTPException(415, f"{kind} files are not supported. Upload a PNG, JPG or WebP.")
    if width * height > MAX_PIXELS:
        raise HTTPException(413, f"The image is {width} x {height} pixels, which is too large to process.")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(415, "This image is damaged and could not be decoded.")
    longest = max(image.shape[:2])
    if longest <= MAX_SIDE:
        return image, None
    small = cv2.resize(image, None, fx=MAX_SIDE / longest, fy=MAX_SIDE / longest, interpolation=cv2.INTER_AREA)
    note = f"Reduced from {image.shape[1]} x {image.shape[0]} to {small.shape[1]} x {small.shape[0]} before reading."
    return small, note


def create_app(engines: dict[str, OCREngine] | None = None) -> FastAPI:
    """Build the app. Tests pass fake engines; normal use gets the real ones."""
    app = FastAPI(title="IndicDoc OCR Bench", version=__version__)
    # Only needed when the page is hosted elsewhere, for example on Vercel.
    origins = [origin.strip() for origin in os.getenv("INDICDOC_ALLOWED_ORIGINS", "").split(",") if origin.strip()]
    if origins:
        app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"])
    pool = engines if engines is not None else {name: make() for name, make in ENGINES.items()}
    if engines is None:
        pool["tesseract"] = TesseractEngine(threads=1, timeout_seconds=30)
    ready: set[tuple[str, str]] = set()
    lock = Lock()  # engines hold model state and are not safe to call from two threads

    @app.get("/health")
    def health() -> dict[str, Any]:
        report = {}
        for name, engine in pool.items():
            status = engine.availability()
            report[name] = {
                "available": status.available,
                "reason": status.reason,
                "version": engine.version() if status.available else None,
            }
        return {"status": "ok", "version": __version__, "engines": report, "preprocessing": PIPELINES}

    @app.post("/ocr")
    def ocr(
        image: Annotated[UploadFile, File()],
        engine: Annotated[str, Form()] = "tesseract",
        preprocessing: Annotated[str, Form()] = "none",
        languages: Annotated[str, Form()] = "en",
        document_type: Annotated[str, Form()] = "auto",
    ) -> dict[str, Any]:
        if engine not in pool:
            raise HTTPException(422, f"Unknown engine '{engine}'. Choose from: {', '.join(pool)}.")
        if preprocessing not in PIPELINES:
            raise HTTPException(422, f"Unknown preprocessing '{preprocessing}'. Choose from: {', '.join(PIPELINES)}.")
        codes = [code.strip() for code in languages.split(",") if code.strip()]
        if not codes or set(codes) - LANGUAGES:
            raise HTTPException(422, "Languages must be a comma-separated list of: en, hi, kn.")
        if document_type not in {"auto", "none", *RULES}:
            raise HTTPException(422, f"Unknown document type. Choose from: auto, none, {', '.join(RULES)}.")
        status = pool[engine].availability()
        if not status.available:
            raise HTTPException(503, f"{engine} is not available: {status.reason}")

        pixels, note = decode_image(image.file.read(MAX_BYTES + 1))
        try:
            with lock:
                key = (engine, ",".join(sorted(codes)))
                if key not in ready:  # keep model loading out of the reported latency
                    pool[engine].warm_up(codes)
                    ready.add(key)
                page = run_page(pool[engine], pixels, codes, preprocessing)
        except UnsupportedLanguages as error:
            raise HTTPException(422, str(error)) from None
        except EngineUnavailable as error:
            raise HTTPException(503, str(error)) from None

        kind = detect_document_type(page.text) if document_type == "auto" else document_type
        fields = extract_fields(page.lines, kind) if kind in RULES else {}
        known = [box.confidence for box in page.boxes if box.confidence is not None]
        return {
            "text": page.text,
            "boxes": [{"polygon": box.corners, "text": box.text, "confidence": box.confidence} for box in page.boxes],
            "document_type": kind if kind in RULES else None,
            "fields": {name: vars(value) for name, value in fields.items()},
            "engine": engine,
            "preprocessing": preprocessing,
            "languages": codes,
            "latency_ms": round(page.latency_ms, 1),
            "preprocess_ms": round(page.preprocess_ms, 1),
            "mean_confidence": round(sum(known) / len(known), 3) if known else None,
            "image": {"width": pixels.shape[1], "height": pixels.shape[0], "note": note},
        }

    def stored_json(path: Path, hint: str) -> JSONResponse:
        if not path.exists():
            raise HTTPException(404, hint)
        return JSONResponse(json.loads(path.read_text(encoding="utf-8")))

    @app.get("/benchmark/summary")
    def benchmark_summary() -> JSONResponse:
        path = ROOT / "results" / "benchmark_summary.json"
        return stored_json(path, "No results yet. Run: python scripts/run_benchmark.py")

    @app.get("/samples")
    def samples() -> JSONResponse:
        path = ROOT / "data" / "samples" / "samples.json"
        return stored_json(path, "No samples yet. Run: python scripts/build_samples.py")

    app.mount("/sample-images", StaticFiles(directory=ROOT / "data" / "samples", check_dir=False))
    app.mount("/", StaticFiles(directory=ROOT / "app" / "static", html=True, check_dir=False))
    return app


app = create_app()
