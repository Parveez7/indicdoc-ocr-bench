import cv2
import numpy as np
import pytest

from indicdoc.engines import Box
from indicdoc.preprocessing import PIPELINES, STEPS, box_to_original, deskew, estimate_skew, preprocess, resolve


@pytest.fixture
def page() -> np.ndarray:
    image = np.full((500, 800, 3), 255, np.uint8)
    for i in range(7):
        cv2.putText(
            image, "Sample line of printed text", (60, 80 + 55 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 2
        )
    return image


def rotate(image: np.ndarray, degrees: float, background: np.ndarray | None = None) -> np.ndarray:
    """Turn the page clockwise, optionally in front of a textured background."""
    height, width = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), -degrees, 0.8)
    out = cv2.warpAffine(image, matrix, (width, height), borderValue=(110, 110, 110))
    if background is not None:
        mask = cv2.warpAffine(np.full((height, width), 255, np.uint8), matrix, (width, height))
        out[mask == 0] = background[mask == 0]
    return out


@pytest.mark.parametrize("step", STEPS)
@pytest.mark.parametrize("channels", ["colour", "gray"])
def test_steps_return_uint8_images(page, step, channels):
    image = page if channels == "colour" else cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
    before = image.copy()
    out, matrix = STEPS[step](image)
    assert out.dtype == np.uint8 and out.ndim in (2, 3) and matrix.shape == (2, 3)
    assert np.array_equal(image, before), "steps must not change their input"


def test_step_shapes_and_values(page):
    assert STEPS["upscale_2x"](page)[0].shape == (1000, 1600, 3)
    assert STEPS["border_pad"](page)[0].shape == (560, 860, 3)
    assert set(np.unique(STEPS["adaptive_threshold"](page)[0])) <= {0, 255}
    assert set(np.unique(STEPS["otsu_threshold"](page)[0])) <= {0, 255}


@pytest.mark.parametrize("angle", [-9, -3, 0, 4, 10])
def test_skew_is_estimated_and_removed(page, angle):
    tilted = rotate(page, angle)
    assert estimate_skew(tilted) == pytest.approx(angle, abs=0.5)
    assert abs(estimate_skew(deskew(tilted)[0])) < 0.5


def test_skew_ignores_wood_grain_behind_the_page(page):
    """Regression test: grain on the desk was once mistaken for lines of text."""
    noise = np.random.default_rng(0).normal(0, 22, page.shape[:2]).astype(np.float32)
    grain = cv2.GaussianBlur(noise, (0, 0), sigmaX=14, sigmaY=1.2)
    desk = np.clip(np.array([82, 98, 120]) + grain[..., None] * 2.2, 0, 255).astype(np.uint8)
    assert estimate_skew(rotate(page, 7, desk)) == pytest.approx(7, abs=0.5)


def test_blank_page_is_not_rotated():
    blank = np.full((300, 300, 3), 255, np.uint8)
    assert estimate_skew(blank) == 0
    assert np.array_equal(deskew(blank)[0], blank)


@pytest.mark.parametrize("name", PIPELINES)
def test_boxes_map_back_to_the_original(page, name):
    tilted = rotate(page, 6)
    _, matrix = preprocess(tilted, name)
    corners = np.array([(100, 100), (300, 120), (295, 160), (95, 140)], float)
    moved = corners @ matrix[:, :2].T + matrix[:, 2]
    restored = box_to_original(Box.from_polygon(moved, "x", 0.5), matrix)
    assert np.allclose(restored.corners, corners, atol=0.2)


def test_resolve():
    assert resolve("deskew+clahe") == ["deskew", "clahe"]
    with pytest.raises(ValueError, match="Unknown preprocessing"):
        resolve("magic")
