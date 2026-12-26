"""Put detected boxes in reading order: lines top to bottom, boxes left to right.

1. Rotate box centres by the page skew, so a tilted photo does not mix up lines.
2. Visit boxes from top to bottom. A box joins the line it overlaps most, if that
   overlap covers at least half of the smaller height. Otherwise it starts a line.
3. Sort lines by vertical position and each line by x.

The same rule runs on every engine's output, so engines are compared on
recognition and not on how they happen to order their results. It assumes one
column of lines: side-by-side paragraphs would be read straight across.
"""

from __future__ import annotations

import math

from .engines.base import Box

MIN_OVERLAP = 0.5


def _level_geometry(box: Box, skew: float) -> tuple[float, float, float]:
    """Return (x centre, y centre, height) after undoing the page skew."""
    angle = math.radians(-skew)
    cx, cy = (box.x_min + box.x_max) / 2, (box.y_min + box.y_max) / 2
    x = cx * math.cos(angle) - cy * math.sin(angle)
    y = cx * math.sin(angle) + cy * math.cos(angle)
    if box.polygon:
        (x0, y0), (x3, y3) = box.polygon[0], box.polygon[3]
        height = math.hypot(x3 - x0, y3 - y0)
    else:
        height = box.y_max - box.y_min
    # An upright box around a tilted line is taller than the text inside it.
    slant = (box.x_max - box.x_min) * abs(math.tan(angle))
    if height > 0.9 * (box.y_max - box.y_min):
        height = max(height - slant, height * 0.35)
    return x, y, max(height, 1.0)


def group_lines(boxes: list[Box], skew: float = 0.0) -> list[list[Box]]:
    """Group boxes into lines. ``skew`` is the text angle in degrees."""
    placed = sorted(((*_level_geometry(box, skew), box) for box in boxes), key=lambda item: item[1])
    lines: list[list[tuple[float, float, float, Box]]] = []
    for item in placed:
        _, y, height, _ = item
        best, best_overlap = None, MIN_OVERLAP
        for line in lines[-4:]:
            line_y = sum(i[1] for i in line) / len(line)
            line_height = sorted(i[2] for i in line)[len(line) // 2]
            top = max(y - height / 2, line_y - line_height / 2)
            bottom = min(y + height / 2, line_y + line_height / 2)
            overlap = (bottom - top) / min(height, line_height)
            if overlap >= best_overlap:
                best, best_overlap = line, overlap
        if best is None:
            lines.append([item])
        else:
            best.append(item)
    lines.sort(key=lambda line: sum(i[1] for i in line) / len(line))
    return [[i[3] for i in sorted(line, key=lambda i: i[0])] for line in lines]


def lines_to_text(lines: list[list[Box]]) -> str:
    return "\n".join(" ".join(box.text for box in line) for line in lines)
