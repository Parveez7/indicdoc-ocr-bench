import math

from indicdoc.engines import Box
from indicdoc.reading_order import group_lines, lines_to_text


def grid(tilt: float = 0.0) -> list[Box]:
    """A 3 x 3 grid of words, optionally rotated about the origin."""
    boxes, t = [], math.radians(tilt)
    for r in range(3):
        for c in range(3):
            x, y = 100 + c * 300, 100 + r * 45
            corners = [(x, y), (x + 120, y), (x + 120, y + 26), (x, y + 26)]
            turned = [(a * math.cos(t) - b * math.sin(t), a * math.sin(t) + b * math.cos(t)) for a, b in corners]
            boxes.append(Box.from_polygon(turned, f"r{r}c{c}", 0.9))
    return boxes


EXPECTED = "r0c0 r0c1 r0c2\nr1c0 r1c1 r1c2\nr2c0 r2c1 r2c2"


def test_orders_shuffled_boxes():
    boxes = grid()
    assert lines_to_text(group_lines(boxes[::-1])) == EXPECTED
    assert lines_to_text(group_lines(boxes[4:] + boxes[:4])) == EXPECTED


def test_tilted_page_needs_the_skew_angle():
    assert lines_to_text(group_lines(grid(6), skew=6)) == EXPECTED
    assert lines_to_text(group_lines(grid(-6), skew=-6)) == EXPECTED
    assert lines_to_text(group_lines(grid(6), skew=0)) != EXPECTED


def test_small_marks_join_their_line():
    boxes = [Box(0, 0, 100, 30, "Total"), Box(110, 22, 116, 30, "."), Box(130, 0, 200, 30, "50")]
    assert lines_to_text(group_lines(boxes)) == "Total . 50"


def test_empty():
    assert group_lines([]) == []
