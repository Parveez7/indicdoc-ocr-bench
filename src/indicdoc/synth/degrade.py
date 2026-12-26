"""Simulated phone-photo conditions. Each effect takes a level from 1 (mild) to 3 (hard)."""

from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np


def _on_desk(image: np.ndarray, rng: np.random.Generator, margin: float = 0.09) -> np.ndarray:
    """Put the page on a darker textured surface, as if it lay on a desk."""
    height, width = image.shape[:2]
    pad = int(max(height, width) * margin)
    shape = (height + 2 * pad, width + 2 * pad, 3)
    base = np.array([82, 98, 120], np.float32) + rng.uniform(-18, 18)
    grain = cv2.GaussianBlur(rng.normal(0, 22, shape[:2]).astype(np.float32), (0, 0), sigmaX=14, sigmaY=1.2)
    desk = np.clip(base + grain[..., None] * 2.2, 0, 255).astype(np.uint8)
    desk[pad : pad + height, pad : pad + width] = image
    return desk


def _desk_colour(desk: np.ndarray) -> tuple[int, int, int]:
    blue, green, red = desk[:20, :].reshape(-1, 3).mean(axis=0)
    return int(blue), int(green), int(red)


def tilt(image: np.ndarray, level: int, rng: np.random.Generator) -> np.ndarray:
    desk = _on_desk(image, rng, 0.14)
    angle = rng.choice([-1, 1]) * ([2.5, 5.5, 9.0][level - 1] + rng.uniform(-0.5, 0.5))
    height, width = desk.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    return cv2.warpAffine(desk, matrix, (width, height), flags=cv2.INTER_CUBIC, borderValue=_desk_colour(desk))


def perspective(image: np.ndarray, level: int, rng: np.random.Generator) -> np.ndarray:
    desk = _on_desk(image, rng)
    height, width = desk.shape[:2]
    shift = [0.035, 0.065, 0.10][level - 1]
    source = np.array([[0, 0], [width, 0], [width, height], [0, height]], np.float32)
    # The far edge of the page shrinks, plus a small independent wobble on each corner.
    inward = np.array([[1, 0.6], [-1, 0.6], [0, 0], [0, 0]], np.float32) * shift
    wobble = rng.uniform(-0.25, 0.25, (4, 2)).astype(np.float32) * shift
    target = source + (inward + wobble) * np.array([width, height], np.float32)
    matrix = cv2.getPerspectiveTransform(source, target.astype(np.float32))
    return cv2.warpPerspective(desk, matrix, (width, height), flags=cv2.INTER_CUBIC, borderValue=_desk_colour(desk))


def blur(image: np.ndarray, level: int, rng: np.random.Generator) -> np.ndarray:
    """Defocus (Gaussian) or hand shake (motion), chosen at random."""
    if rng.random() < 0.5:
        return cv2.GaussianBlur(image, (0, 0), [1.3, 2.0, 2.8][level - 1])
    length = [5, 8, 11][level - 1]
    kernel = np.zeros((length, length), np.float32)
    kernel[length // 2] = 1
    matrix = cv2.getRotationMatrix2D(((length - 1) / 2, (length - 1) / 2), float(rng.uniform(0, 180)), 1)
    kernel = cv2.warpAffine(kernel, matrix, (length, length))
    return cv2.filter2D(image, -1, kernel / kernel.sum())


def low_light(image: np.ndarray, level: int, rng: np.random.Generator) -> np.ndarray:
    gain, noise = [(0.45, 5), (0.30, 8), (0.20, 11)][level - 1]
    dark = image.astype(np.float32) * gain + 12 + rng.normal(0, noise, image.shape)
    return np.clip(dark, 0, 255).astype(np.uint8)


def shadow(image: np.ndarray, level: int, rng: np.random.Generator) -> np.ndarray:
    height, width = image.shape[:2]
    angle = rng.uniform(0, 2 * np.pi)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    ramp = (xx / width - 0.5) * np.cos(angle) + (yy / height - 0.5) * np.sin(angle)
    strength = [0.45, 0.62, 0.78][level - 1]
    mask = 1 - strength / (1 + np.exp(-(ramp + rng.uniform(-0.1, 0.1)) * 14))
    return np.clip(image * mask[..., None], 0, 255).astype(np.uint8)


def low_res(image: np.ndarray, level: int, rng: np.random.Generator) -> np.ndarray:
    """Shrink and keep small. Upscaling back would hide the condition being tested."""
    scale = [0.60, 0.48, 0.38][level - 1]
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def jpeg(image: np.ndarray, level: int, rng: np.random.Generator) -> np.ndarray:
    quality = [22, 12, 7][level - 1]
    encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])[1]
    return cv2.imdecode(encoded, cv2.IMREAD_COLOR)


def combined(image: np.ndarray, level: int, rng: np.random.Generator) -> np.ndarray:
    """A plausible bad photo: tilted, shadowed, slightly soft and compressed."""
    out = tilt(image, level, rng)
    out = shadow(out, max(1, level - 1), rng)
    out = cv2.GaussianBlur(out, (0, 0), [0.7, 1.0, 1.3][level - 1])
    noisy = out.astype(np.float32) + rng.normal(0, 4, out.shape)
    out = np.clip(noisy, 0, 255).astype(np.uint8)
    encoded = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, [60, 45, 35][level - 1]])[1]
    return cv2.imdecode(encoded, cv2.IMREAD_COLOR)


Degradation = Callable[[np.ndarray, int, np.random.Generator], np.ndarray]

DEGRADATIONS: dict[str, Degradation] = {
    "tilt": tilt,
    "perspective": perspective,
    "blur": blur,
    "low_light": low_light,
    "shadow": shadow,
    "low_res": low_res,
    "jpeg": jpeg,
    "combined": combined,
}
