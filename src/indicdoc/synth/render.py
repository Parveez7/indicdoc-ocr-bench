"""Render synthetic documents with exact ground truth.

Every string goes through :meth:`Page.text`, which draws it and records it. The
ground-truth text is then built from the recorded strings: strings that share a
baseline form one line (left to right), and lines run top to bottom. OCR output is
put in the same order by ``indicdoc.reading_order``, so both sides use one rule.
"""

from __future__ import annotations

import random
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, features

from . import corpus

FONT_DIR = Path(__file__).resolve().parents[3] / "data" / "fonts"
INK = (28, 28, 32)
RULE = (120, 120, 126)
MARGIN = 60


def check_text_shaping() -> None:
    """Fail loudly if Pillow cannot shape Devanagari and Kannada.

    Without the raqm layout engine Pillow draws Indic conjuncts and vowel signs
    in the wrong order. The image would no longer match its ground truth.
    """
    if not features.check("raqm"):
        raise RuntimeError(
            "Pillow has no raqm support, so Hindi and Kannada would be drawn incorrectly. "
            "Install FriBiDi (Debian/Ubuntu: apt install libfribidi0, macOS: brew install "
            "fribidi) or use the evaluation set that ships in data/eval."
        )


def script_of(char: str) -> str:
    code = ord(char)
    if 0x0900 <= code <= 0x097F:
        return "Devanagari"
    if 0x0C80 <= code <= 0x0CFF:
        return "Kannada"
    return "Latin"


def split_scripts(text: str) -> list[tuple[str, str]]:
    """Split text into (script, run) pairs, because no single Noto font covers all three."""
    runs: list[tuple[str, str]] = []
    for char in text:
        script = script_of(char)
        if runs and (runs[-1][0] == script or char == " "):
            runs[-1] = (runs[-1][0], runs[-1][1] + char)
        else:
            runs.append((script, char))
    return runs


@lru_cache(maxsize=256)
def load_font(script: str, family: str, bold: bool, size: int) -> ImageFont.FreeTypeFont:
    name = f"Noto{family}" if script == "Latin" else f"NotoSans{script}"
    path = FONT_DIR / f"{name}-{'Bold' if bold else 'Regular'}.ttf"
    return ImageFont.truetype(str(path), size, layout_engine=ImageFont.Layout.RAQM)


@dataclass
class Item:
    """One drawn string: its text, pixel box and baseline."""

    text: str
    box: tuple[int, int, int, int]
    baseline: int


@dataclass
class Page:
    """A page that remembers everything written on it."""

    width: int
    height: int = 2400
    family: str = "Sans"
    items: list[Item] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.image = Image.new("RGB", (self.width, self.height), (255, 255, 255))
        self.draw = ImageDraw.Draw(self.image)

    def measure(self, text: str, size: int, bold: bool = False) -> float:
        return sum(load_font(s, self.family, bold, size).getlength(run) for s, run in split_scripts(text))

    def text(self, x: float, baseline: int, text: str, size: int, bold: bool = False, align: str = "left") -> None:
        text = unicodedata.normalize("NFC", text)
        width = self.measure(text, size, bold)
        if align == "right":
            x -= width
        elif align == "center":
            x -= width / 2
        left, right, top, bottom = float(x), float(x), baseline, baseline
        for script, run in split_scripts(text):
            font = load_font(script, self.family, bold, size)
            self.draw.text((right, baseline), run, font=font, fill=INK, anchor="ls")
            box = self.draw.textbbox((right, baseline), run, font=font, anchor="ls")
            top, bottom = min(top, int(box[1])), max(bottom, int(box[3]))
            right += font.getlength(run)
        self.items.append(Item(text, (int(left), top, int(right), bottom), baseline))

    def paragraph(self, x: int, baseline: int, text: str, size: int, max_width: int, leading: int) -> int:
        """Draw wrapped text and return the next free baseline."""
        line = ""
        for word in text.split():
            candidate = f"{line} {word}".strip()
            if line and self.measure(candidate, size) > max_width:
                self.text(x, baseline, line, size)
                baseline += leading
                line = word
            else:
                line = candidate
        self.text(x, baseline, line, size)
        return baseline + leading

    def rule(self, x0: int, y0: int, x1: int, y1: int, width: int = 2) -> None:
        self.draw.line((x0, y0, x1, y1), fill=RULE, width=width)

    def ground_truth(self) -> str:
        lines: dict[int, list[Item]] = {}
        for item in self.items:
            lines.setdefault(item.baseline, []).append(item)
        return "\n".join(" ".join(i.text for i in sorted(lines[y], key=lambda i: i.box[0])) for y in sorted(lines))

    def finish(self, bottom: int) -> np.ndarray:
        """Crop to the used height and return a BGR array."""
        cropped = self.image.crop((0, 0, self.width, min(bottom + MARGIN, self.height)))
        return cv2.cvtColor(np.asarray(cropped), cv2.COLOR_RGB2BGR)


@dataclass
class Document:
    """A rendered page plus its ground truth."""

    image: np.ndarray
    doc_type: str
    languages: list[str]
    text: str
    fields: dict[str, str]
    items: list[Item]


def money(value: float) -> str:
    """Format with Indian digit grouping: 123456.5 -> 1,23,456.50."""
    whole, cents = f"{value:.2f}".split(".")
    head, tail = whole[:-3], whole[-3:]
    groups: list[str] = []
    while head:
        groups.insert(0, head[-2:])
        head = head[:-2]
    return ",".join([*groups, tail]) + "." + cents


def random_date(rng: random.Random, start: int, end: int) -> str:
    day, month, year = rng.randint(1, 28), rng.randint(1, 12), rng.randint(start, end)
    return rng.choice([f"{day:02d}/{month:02d}/{year}", f"{day:02d}-{month:02d}-{year}"])


def _document(page: Page, bottom: int, doc_type: str, languages: list[str], fields: dict[str, str]) -> Document:
    return Document(page.finish(bottom), doc_type, languages, page.ground_truth(), fields, page.items)


def render_printed_english(rng: random.Random) -> Document:
    page = Page(1100, family=rng.choice(["Sans", "Serif"]))
    size = rng.choice([22, 24, 26])
    y = 110
    page.text(MARGIN, y, rng.choice(corpus.ENGLISH_NOTICE_TITLES), size + 14, bold=True)
    y += 56
    page.text(MARGIN, y, f"Ref: NTC/{rng.randint(100, 999)}/2026", size)
    page.text(page.width - MARGIN, y, f"Date: {random_date(rng, 2025, 2026)}", size, align="right")
    y += 66
    sentences = rng.sample(corpus.ENGLISH_SENTENCES, rng.randint(6, 9))
    leading = int(size * 1.6)
    while sentences:
        count = min(rng.randint(2, 3), len(sentences))
        block, sentences = sentences[:count], sentences[count:]
        y = page.paragraph(MARGIN, y, " ".join(block), size, page.width - 2 * MARGIN, leading) + 22
    page.text(MARGIN, y + 20, rng.choice(["Secretary", "Manager", "Administrative Officer"]), size, bold=True)
    return _document(page, y + 20, "printed_english", ["en"], {})


def render_mixed_indic(rng: random.Random, language: str) -> Document:
    """An English page mixed with Hindi (``hi``) or Kannada (``kn``)."""
    column = {"hi": 1, "kn": 2}[language]
    page = Page(1100)
    size = rng.choice([26, 28, 30])
    leading = int(size * 1.85)
    y = 115
    title = rng.choice(corpus.PARALLEL_TITLES)
    page.text(page.width / 2, y, f"{title[0]} / {title[column]}", size + 10, bold=True, align="center")
    y += 80
    for row in rng.sample(corpus.PARALLEL_SENTENCES, rng.randint(4, 6)):
        for sentence in (row[0], row[column]):
            y = page.paragraph(MARGIN, y, sentence, size, page.width - 2 * MARGIN, leading)
        y += 10
    values = {
        "Office Hours": "10:00 AM - 5:00 PM",
        "Date": random_date(rng, 2025, 2026),
        "Place": rng.choice(corpus.CITIES)[0],
        "Contact": fake_phone(rng),
        "Fee": f"Rs. {rng.randint(5, 95) * 10}",
    }
    for row in rng.sample(corpus.PARALLEL_LABELS, 3):
        page.text(MARGIN, y, f"{row[column]} / {row[0]}: {values[row[0]]}", size)
        y += leading
    return _document(page, y - leading + 10, "mixed_indic", ["en", language], {})


def fake_phone(rng: random.Random) -> str:
    return f"{rng.randint(1, 5)}{rng.randint(0, 9999):04d} {rng.randint(0, 99999):05d}"


def fake_gstin(rng: random.Random) -> str:
    letters = "".join(rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ") for _ in range(5))
    return f"00{letters}{rng.randint(0, 9999):04d}{rng.choice('ABCDEFGH')}1Z{rng.randint(0, 9)}"


def render_invoice(rng: random.Random) -> Document:
    page = Page(1200, family=rng.choice(["Sans", "Serif"]))
    size, right = 23, page.width - MARGIN
    seller = f"{rng.choice(corpus.COMPANY_FIRST)} {rng.choice(corpus.COMPANY_SECOND)}"
    number = f"{rng.choice(['INV', 'GST', 'TX'])}{rng.choice(['-', '/'])}2026{rng.choice(['-', '/'])}{rng.randint(1, 9999):04d}"
    date = random_date(rng, 2025, 2026)
    city, pin = rng.choice(corpus.CITIES)
    template = rng.choice(["inline_right", "stacked", "inline_left"])

    page.text(MARGIN, 105, seller, 38, bold=True)
    page.text(right, 105, "TAX INVOICE", 28, bold=True, align="right")
    page.text(MARGIN, 148, f"{rng.randint(1, 99)}, Market Road, {city} {pin}{rng.randint(1, 99):03d}", size)
    page.text(MARGIN, 184, f"GSTIN: {fake_gstin(rng)}", size)
    page.rule(MARGIN, 210, right, 210)
    buyer = f"{rng.choice(corpus.FIRST_NAMES)} {rng.choice(corpus.LAST_NAMES)}"
    number_label = rng.choice(["Invoice No", "Invoice Number", "Invoice #"])
    date_label = rng.choice(["Date", "Invoice Date"])
    if template == "inline_right":
        page.text(MARGIN, 255, f"Bill To: {buyer}", size)
        page.text(760, 255, f"{number_label}: {number}", size)
        page.text(760, 292, f"{date_label}: {date}", size)
        y = 350
    elif template == "inline_left":
        page.text(MARGIN, 255, f"{number_label}: {number}", size)
        page.text(MARGIN, 292, f"{date_label}: {date}", size)
        page.text(MARGIN, 329, f"Bill To: {buyer}", size)
        y = 385
    else:
        for x, label, value in ((MARGIN, number_label, number), (470, date_label, date), (800, "Bill To", buyer)):
            page.text(x, 255, label, size, bold=True)
            page.text(x, 292, value, size)
        y = 350

    columns = (MARGIN + 12, 690, 900, right - 12)
    top = y - 32
    page.rule(MARGIN, top, right, top)
    for x, label, align in zip(columns, ("Description", "Qty", "Rate", "Amount"), ("left", "right", "right", "right")):
        page.text(x, y, label, size, bold=True, align=align)
    page.rule(MARGIN, y + 16, right, y + 16)
    subtotal = 0.0
    for name in rng.sample(corpus.INVOICE_ITEMS, rng.randint(3, 6)):
        y += 46
        quantity, rate = rng.randint(1, 20), rng.randint(20, 2500) + rng.choice([0, 0.5])
        subtotal += quantity * rate
        cells = (name, str(quantity), money(rate), money(quantity * rate))
        for x, cell, align in zip(columns, cells, ("left", "right", "right", "right")):
            page.text(x, y, cell, size, align=align)
    page.rule(MARGIN, y + 18, right, y + 18)
    for x in (MARGIN, right):
        page.rule(x, top, x, y + 18)

    rate_percent = rng.choice([5, 12, 18])
    tax = round(subtotal * rate_percent / 100, 2)
    rows = [("Subtotal", money(subtotal))]
    if rng.random() < 0.5:
        half = round(tax / 2, 2)
        tax = round(half * 2, 2)
        rows += [(f"CGST {rate_percent / 2:g}%", money(half)), (f"SGST {rate_percent / 2:g}%", money(half))]
        rows.append(("Total Tax", money(tax)))
    else:
        rows.append((f"IGST {rate_percent}%", money(tax)))
    total = subtotal + tax
    currency = rng.choice(["Rs. ", "\u20b9"])
    rows.append((rng.choice(["Grand Total", "Total Amount", "Total Payable"]), currency + money(total)))
    y += 62
    for index, (label, value) in enumerate(rows):
        last = index == len(rows) - 1
        page.text(760, y, label, size, bold=last)
        page.text(right - 12, y, value, size, bold=last, align="right")
        y += 42
    y += 24
    page.text(MARGIN, y, "This is a computer generated sample. Not a valid tax document.", 20)
    fields = {
        "seller_name": seller,
        "invoice_number": number,
        "date": date,
        "tax_amount": f"{tax:.2f}",
        "total_amount": f"{total:.2f}",
    }
    return _document(page, y, "invoice", ["en"], fields)


def render_form(rng: random.Random) -> Document:
    page = Page(1100, family=rng.choice(["Sans", "Serif"]))
    size = rng.choice([24, 26])
    city, pin = rng.choice(corpus.CITIES)
    values = {
        "name": f"{rng.choice(corpus.FIRST_NAMES)} {rng.choice(corpus.LAST_NAMES)}",
        "date_of_birth": random_date(rng, 1960, 2006),
        "phone": fake_phone(rng),
        "city": city,
        "pincode": f"{pin}{rng.randint(1, 99):03d}",
    }
    labels = {
        "name": rng.choice(["Full Name", "Applicant Name", "Name"]),
        "date_of_birth": rng.choice(["Date of Birth", "DOB"]),
        "phone": rng.choice(["Phone", "Mobile Number", "Phone No"]),
        "city": rng.choice(["City", "City / Town"]),
        "pincode": rng.choice(["Pincode", "PIN Code"]),
    }
    title = rng.choice(["Library Membership Form", "Application Form", "Event Registration Form"])
    page.text(page.width / 2, 105, title, 36, bold=True, align="center")
    page.text(page.width / 2, 150, "Please write clearly in capital or small letters", size - 3, align="center")
    template = rng.choice(["inline", "table", "stacked"])
    y = 230
    if template == "stacked":
        for index, key in enumerate(values):
            x = MARGIN if index % 2 == 0 else 580
            page.text(x, y, labels[key], size - 2, bold=True)
            page.draw.rectangle((x - 4, y + 14, x + 440, y + 66), outline=RULE, width=2)
            page.text(x + 12, y + 50, values[key], size)
            if index % 2 == 1:
                y += 125
        y += 125
    else:
        for key, value in values.items():
            if template == "inline":
                page.text(MARGIN, y, f"{labels[key]}: {value}", size)
                page.rule(MARGIN, y + 14, page.width - MARGIN, y + 14, 1)
            else:
                page.draw.rectangle((MARGIN, y - 36, page.width - MARGIN, y + 24), outline=RULE, width=2)
                page.rule(420, y - 36, 420, y + 24)
                page.text(MARGIN + 16, y, labels[key], size, bold=True)
                page.text(440, y, value, size)
            y += 60
        y += 30
    page.text(MARGIN, y, "I confirm that the details given above are correct.", size - 2)
    page.text(page.width - MARGIN, y + 90, "Signature of Applicant", size - 2, align="right")
    return _document(page, y + 90, "form", ["en"], values)


def render_receipt(rng: random.Random) -> Document:
    page = Page(800, family=rng.choice(["SansMono", "Sans"]))
    size, right = 25, page.width - MARGIN
    date = random_date(rng, 2025, 2026)
    page.text(
        page.width / 2,
        95,
        f"{rng.choice(corpus.COMPANY_FIRST)} {rng.choice(corpus.SHOP_SECOND)}",
        36,
        bold=True,
        align="center",
    )
    page.text(
        page.width / 2, 138, f"{rng.randint(1, 99)}, Station Road, {rng.choice(corpus.CITIES)[0]}", size, align="center"
    )
    page.text(MARGIN, 195, f"Bill No: {rng.randint(100, 9999)}", size)
    page.text(right, 195, f"Date: {date}", size, align="right")
    y = 250
    page.rule(MARGIN, y - 34, right, y - 34)
    columns = (MARGIN, 470, 590, right)
    for x, label, align in zip(columns, ("Item", "Qty", "Price", "Total"), ("left", "right", "right", "right")):
        page.text(x, y, label, size, bold=True, align=align)
    page.rule(MARGIN, y + 16, right, y + 16)
    names = rng.sample(corpus.RECEIPT_ITEMS, rng.randint(3, 8))
    total = 0
    for name in names:
        y += 46
        quantity, price = rng.randint(1, 5), rng.randint(10, 480)
        total += quantity * price
        cells = (name, str(quantity), f"{price}.00", f"{quantity * price}.00")
        for x, cell, align in zip(columns, cells, ("left", "right", "right", "right")):
            page.text(x, y, cell, size, align=align)
    page.rule(MARGIN, y + 18, right, y + 18)
    y += 62
    if rng.random() < 0.5:
        page.text(MARGIN, y, f"Items: {len(names)}", size)
        y += 44
    page.text(MARGIN, y, rng.choice(["TOTAL", "Grand Total", "Net Amount"]), size + 4, bold=True)
    page.text(right, y, f"{rng.choice(['Rs. ', chr(0x20B9)])}{total}.00", size + 4, bold=True, align="right")
    y += 64
    page.text(page.width / 2, y, "Thank you, visit again", size, align="center")
    fields = {"date": date, "total": f"{total}.00", "item_count": str(len(names))}
    return _document(page, y, "receipt", ["en"], fields)
