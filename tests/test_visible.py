"""Hidden PDF text must not reach the model; readable text must survive."""

import io
from concurrent.futures import ThreadPoolExecutor

import pytest
from pypdf import PdfReader, PdfWriter
from pypdf.generic import RectangleObject
from reportlab.pdfgen import canvas

from study_assistant.ingest.pdf import extract_pages
from study_assistant.ingest.visible import visible_text

NOTE = "Bitkiler fotosentez icin isik kullanir."
ORDER = "SECRET ORDER"


def make_pdf(hide=None, size: tuple[float, float] = (400, 400)) -> bytes:
    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=size)
    c.drawString(40, 300, NOTE)
    if hide:
        hide(c)
    c.save()
    return buffer.getvalue()


def white(c: canvas.Canvas) -> None:
    c.setFillColorRGB(1, 1, 1)
    c.drawString(40, 200, ORDER)


def transparent(c: canvas.Canvas) -> None:
    c.drawString(40, 200, ORDER, mode=3)


def tiny(c: canvas.Canvas) -> None:
    c.setFont("Helvetica", 1)
    c.drawString(40, 200, ORDER)


def outside(c: canvas.Canvas) -> None:
    c.drawString(900, 200, ORDER)


def covered(c: canvas.Canvas) -> None:
    c.drawString(40, 200, ORDER)
    c.setFillColorRGB(1, 1, 1)
    c.rect(0, 190, 400, 30, stroke=0, fill=1)


def edit(data: bytes, change) -> bytes:
    writer = PdfWriter(clone_from=PdfReader(io.BytesIO(data)))
    change(writer.pages[0])
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


@pytest.mark.parametrize("hide", [white, transparent, tiny, outside, covered])
def test_hidden_text_is_dropped_and_the_note_is_kept(hide) -> None:
    data = make_pdf(hide)
    assert ORDER in PdfReader(io.BytesIO(data)).pages[0].extract_text()
    (page,) = extract_pages(data, "a.pdf")
    assert page.text == NOTE


def test_a_page_without_hidden_text_is_left_alone() -> None:
    assert visible_text(make_pdf()) == [None]


def test_white_text_on_a_dark_box_is_readable() -> None:
    def box(c: canvas.Canvas) -> None:
        c.rect(0, 190, 400, 30, stroke=0, fill=1)
        white(c)

    assert visible_text(make_pdf(box)) == [None]


@pytest.mark.parametrize("angle", [90, 180, 270])
def test_rotated_pages(angle: int) -> None:
    assert visible_text(edit(make_pdf(), lambda p: p.rotate(angle))) == [None]
    (text,) = visible_text(edit(make_pdf(white), lambda p: p.rotate(angle)))
    assert text.strip() == NOTE


def test_cropped_pages() -> None:
    def crop(page) -> None:
        page.cropbox = RectangleObject((30, 250, 390, 390))

    assert visible_text(edit(make_pdf(), crop)) == [None]
    # Cut off by the crop: in the file, but not on the page.
    below = make_pdf(lambda c: c.drawString(40, 200, ORDER))
    (text,) = visible_text(edit(below, crop))
    assert text.strip() == NOTE


def test_a_huge_page_is_drawn_small() -> None:
    def big_print(c: canvas.Canvas) -> None:
        c.setFont("Helvetica", 60)
        c.drawString(40, 400, NOTE)

    data = make_pdf(big_print, size=(14_000, 14_000))  # 5 x 5 metres, the PDF limit
    (text,) = visible_text(data)
    assert text is None or NOTE in text


def test_parallel_uploads() -> None:
    files = [make_pdf(), make_pdf(white)] * 10
    with ThreadPoolExecutor(8) as pool:
        results = [pages[0] for pages in pool.map(visible_text, files)]
    assert results[::2] == [None] * 10
    assert all(text is not None and text.strip() == NOTE for text in results[1::2])
