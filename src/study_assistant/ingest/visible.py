"""Find PDF text that a reader cannot see, by looking at the drawn page.

Hidden text (white, transparent, covered, tiny or outside the page) can carry orders for the
language model that the person who uploaded the file never notices.
"""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING

import pypdfium2 as pdfium

if TYPE_CHECKING:
    import numpy as np

SCALE = 3  # pixels per point
MAX_PIXELS = 6000  # longest side of the drawing, so a huge page cannot use up the memory
MIN_HEIGHT = 4.0  # points; anything smaller cannot be read at normal zoom
MIN_CONTRAST = 40  # of 255, between the darkest and lightest pixel of a character

_LOCK = threading.Lock()  # PDFium must not be used from two threads at once


def _page_text(page: pdfium.PdfPage) -> tuple[str, bool]:
    page.set_rotation(0)  # character boxes ignore rotation, so the drawing must too
    x0, _, _, y1 = page.get_bbox()
    scale = min(SCALE, MAX_PIXELS / max(page.get_size()))
    image: np.ndarray = page.render(scale=scale, grayscale=True).to_numpy()
    text = page.get_textpage()

    def is_visible(i: int) -> bool:
        _, low, _, high = text.get_charbox(i, loose=True)
        if high - low < MIN_HEIGHT:
            return False
        left, bottom, right, top = text.get_charbox(i)
        rows = slice(max(0, int((y1 - top) * scale)), max(0, int((y1 - bottom) * scale) + 1))
        cols = slice(max(0, int((left - x0) * scale)), max(0, int((right - x0) * scale) + 1))
        pixels = image[rows, cols]
        return pixels.size > 0 and int(pixels.max()) - int(pixels.min()) >= MIN_CONTRAST

    chars = [text.get_text_range(i, 1) for i in range(text.count_chars())]
    keep = [not char.strip() or is_visible(i) for i, char in enumerate(chars)]
    return "".join(c for c, k in zip(chars, keep, strict=True) if k), not all(keep)


def visible_text(data: bytes) -> list[str | None]:
    """Per page: the text a reader can see, or None if nothing on the page is hidden."""
    with _LOCK, pdfium.PdfDocument(data) as pdf:
        pages = (_page_text(page) for page in pdf)
        return [text if hidden else None for text, hidden in pages]
