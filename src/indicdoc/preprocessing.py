"""Composable OpenCV preprocessing.

Each step returns the new image and the 2x3 affine matrix that maps old pixel
coordinates to new ones. Chaining the matrices lets the demo draw boxes on the
original photo even when OCR ran on an upscaled, rotated or padded copy.
"""

from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np

from .engines.base import Box

StepResult = tuple[np.ndarray, np.ndarray]
IDENTITY = np.array([[1, 0, 0], [0, 1, 0]], np.float64)
MAX_SKEW_DEGREES = 20.0


def _gray(image: np.ndarray) -> np.ndarray:
    return image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def grayscale(image: np.ndarray) -> StepResult:
    return _gray(image), IDENTITY


def upscale_2x(image: np.ndarray) -> StepResult:
    """Cubic interpolation. This adds pixels, not detail: it is not learned super-resolution."""
    out = cv2.resize(image, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    return out, np.array([[2, 0, 0], [0, 2, 0]], np.float64)


def denoise(image: np.ndarray) -> StepResult:
    """3x3 median filter. Chosen over fastNlMeans, which takes seconds per page on a CPU."""
    return cv2.medianBlur(image, 3), IDENTITY


def clahe(image: np.ndarray) -> StepResult:
    """Local contrast enhancement on 8x8 tiles, with clipping to limit noise amplification."""
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(_gray(image)), IDENTITY


def adaptive_threshold(image: np.ndarray) -> StepResult:
    """Binarise against the local Gaussian-weighted mean, so shadows do not black out text."""
    block = max(15, min(image.shape[:2]) // 30 | 1)
    method, kind = cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY
    return cv2.adaptiveThreshold(_gray(image), 255, method, kind, block, 12), IDENTITY


def otsu_threshold(image: np.ndarray) -> StepResult:
    """Binarise with one global threshold picked from the histogram."""
    return cv2.threshold(_gray(image), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1], IDENTITY


def sharpen(image: np.ndarray) -> StepResult:
    """Unsharp mask: add back the difference between the image and a blurred copy."""
    return cv2.addWeighted(image, 1.6, cv2.GaussianBlur(image, (0, 0), 1.5), -0.6, 0), IDENTITY


def border_pad(image: np.ndarray, size: int = 30) -> StepResult:
    white = (255, 255, 255) if image.ndim == 3 else 255
    out = cv2.copyMakeBorder(image, size, size, size, size, cv2.BORDER_CONSTANT, value=white)
    return out, np.array([[1, 0, size], [0, 1, size]], np.float64)


def estimate_skew(image: np.ndarray) -> float:
    """Estimate text-line angle in degrees (positive means lines fall to the right).

    Dark marks are isolated and smeared sideways until each line becomes one blob. The
    angle is the length-weighted median of the long, thin blobs. Returns 0 when
    fewer than three such blobs exist, because rotating on weak evidence is worse
    than not rotating.
    """
    gray = _gray(image)
    scale = min(1.0, 1200 / max(gray.shape))
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    # Black-hat keeps marks that are much darker than their surroundings. Weak texture
    # behind the page, such as wood grain, falls below the Otsu threshold.
    contrast = cv2.morphologyEx(small, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25)))
    ink = cv2.threshold(contrast, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    smeared = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (19, 1)))
    contours, _ = cv2.findContours(smeared, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    angles, weights = [], []
    for contour in contours:
        (_, _), (width, height), angle = cv2.minAreaRect(contour)
        if width < height:
            width, height, angle = height, width, angle - 90
        angle = (angle + 90) % 180 - 90
        # Rules and page edges are long too, so require some height to count as text.
        if width >= 60 and 5 <= height <= width / 4 and abs(angle) <= MAX_SKEW_DEGREES:
            angles.append(angle)
            weights.append(width)
    if len(angles) < 3:
        return 0.0
    order = np.argsort(angles)
    cumulative = np.cumsum(np.array(weights)[order])
    return float(np.array(angles)[order][np.searchsorted(cumulative, cumulative[-1] / 2)])


def deskew(image: np.ndarray) -> StepResult:
    """Rotate so that text lines are level. Skips angles below 0.3 degrees."""
    angle = estimate_skew(image)
    if abs(angle) < 0.3:
        return image, IDENTITY
    height, width = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    cos, sin = abs(matrix[0, 0]), abs(matrix[0, 1])
    new_width, new_height = int(height * sin + width * cos), int(height * cos + width * sin)
    matrix[0, 2] += (new_width - width) / 2
    matrix[1, 2] += (new_height - height) / 2
    out = cv2.warpAffine(image, matrix, (new_width, new_height), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return out, matrix


STEPS: dict[str, Callable[[np.ndarray], StepResult]] = {
    "grayscale": grayscale,
    "upscale_2x": upscale_2x,
    "denoise": denoise,
    "clahe": clahe,
    "adaptive_threshold": adaptive_threshold,
    "otsu_threshold": otsu_threshold,
    "deskew": deskew,
    "sharpen": sharpen,
    "border_pad": border_pad,
}

PIPELINES: dict[str, list[str]] = {
    "none": [],
    "basic": ["grayscale", "upscale_2x", "clahe"],
    "full": ["grayscale", "denoise", "deskew", "clahe", "adaptive_threshold", "border_pad"],
    "full_no_threshold": ["grayscale", "denoise", "deskew", "clahe", "border_pad"],
}


def resolve(name: str) -> list[str]:
    """Turn a pipeline name, or steps joined with ``+`` such as ``deskew+clahe``, into steps."""
    if name in PIPELINES:
        return PIPELINES[name]
    steps = name.split("+")
    unknown = [step for step in steps if step not in STEPS]
    if unknown:
        raise ValueError(f"Unknown preprocessing '{name}'. Pipelines: {list(PIPELINES)}. Steps: {list(STEPS)}.")
    return steps


def preprocess(image: np.ndarray, name: str = "none") -> StepResult:
    """Apply a pipeline. Returns the image and the original-to-processed matrix."""
    total = np.vstack([IDENTITY, [0, 0, 1]])
    for step in resolve(name):
        image, matrix = STEPS[step](image)
        total = np.vstack([matrix, [0, 0, 1]]) @ total
    return image, total[:2]


def box_to_original(box: Box, matrix: np.ndarray) -> Box:
    """Map a box found on the processed image back onto the original image."""
    inverse = cv2.invertAffineTransform(matrix)
    points = np.array(box.corners) @ inverse[:, :2].T + inverse[:, 2]
    return Box.from_polygon(points.round(1), box.text, box.confidence)
