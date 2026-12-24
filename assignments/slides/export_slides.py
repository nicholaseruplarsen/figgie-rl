# /// script
# requires-python = ">=3.11"
# dependencies = ["playwright", "python-pptx", "pymupdf", "pillow", "numpy"]
# ///
"""Export index.html to slides.pdf and slides.pptx, then check both against the web page.

PDF: Chromium print through the page's own @page rule, so it equals the Export PDF button.
PPTX: a 2x capture of each section as a full-bleed 16:9 picture, with data-notes as speaker notes.

    uv run assignments/slides/export_slides.py [--qa DIR]
"""
import argparse
import io
import sys
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image
from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
OVERFLOW = """() => [...document.querySelectorAll('.slide')].flatMap(s => {
  const f = s.querySelector('.foot'), foot = f ? f.getBoundingClientRect().top : Infinity, R = s.getBoundingClientRect(), bad = [];
  for (const e of s.querySelectorAll('*')) {
    const r = e.getBoundingClientRect(); if (!r.width || !r.height) continue;
    const inFoot = f && (e === f || f.contains(e));
    if (r.left < R.left + 60 || r.right > R.right - 60 || r.bottom > R.bottom - 20) bad.push([s.id, 'edge', e.tagName, e.textContent.trim().slice(0, 40)]);
    else if (!inFoot && r.bottom > foot - 4) bad.push([s.id, 'footer', e.tagName, e.textContent.trim().slice(0, 40)]);
    if (e.scrollWidth > e.clientWidth + 1 && e.clientWidth && !e.closest('svg')) bad.push([s.id, 'inner', e.tagName, e.textContent.trim().slice(0, 40)]);
  }
  return bad; })"""


def launch(p):
    try:
        return p.chromium.launch()
    except Exception:  # the pinned build is missing, use the newest one installed
        found = sorted(Path.home().glob(".cache/ms-playwright/chromium-*/chrome-linux*/chrome"))
        if not found:
            sys.exit("No Chromium. Run: uv run --with playwright playwright install chromium")
        return p.chromium.launch(executable_path=str(found[-1]))


def deck_view(b, slides):
    """Deck view must show the same pixels as scroll view, one slide at a time, and print the same page count."""
    page = b.new_page(viewport={"width": 1312, "height": 900}, device_scale_factor=2)  # fits a slide at scale 1
    page.goto((HERE / "index.html").as_uri() + "?view=deck")
    page.evaluate("document.fonts.ready")
    page.add_style_tag(content=".bar { visibility: hidden }")
    bad = []
    for i, s in enumerate(slides, 1):
        shown = page.locator("section.slide:visible")
        diff = np.abs(pixels(shown.first.screenshot()) - pixels(s["png"])).mean() / 255 if shown.count() == 1 else 1
        if diff > .002:
            bad.append(f"deck view slide {i}: {diff:.2%} differs from scroll view")
        page.keyboard.press("ArrowRight")
    n = len(pymupdf.open("pdf", page.pdf(prefer_css_page_size=True, print_background=True)))
    if n != len(slides):
        bad.append(f"printing from deck view gives {n} pages")
    print(f"deck view: {len(slides)} slides compared with scroll view, prints {n} pages")
    return bad


def pixels(png):
    return np.asarray(Image.open(io.BytesIO(png)).convert("RGB"), dtype=np.int16)


def capture():
    with sync_playwright() as p:
        b = launch(p)
        page = b.new_page(viewport={"width": 1440, "height": 900}, device_scale_factor=2)
        page.goto((HERE / "index.html").as_uri())
        page.evaluate("document.fonts.ready")
        page.evaluate("document.body.classList.add('capture')")
        slides = [dict(png=s.screenshot(), notes=s.get_attribute("data-notes"), title=s.locator("h1, h2").first.inner_text())
                  for s in page.locator("section.slide").all()]
        bad = page.evaluate(OVERFLOW)
        page.pdf(path=HERE / "slides.pdf", prefer_css_page_size=True, print_background=True)
        bad += deck_view(b, slides)
        b.close()
    return slides, bad


def write_pptx(slides):
    from pptx import Presentation
    from pptx.util import Emu, Inches
    deck = Presentation()
    deck.slide_width, deck.slide_height = Emu(12192000), Inches(7.5)  # PowerPoint's own 13.333in widescreen
    deck.core_properties.title = slides[0]["title"]
    deck.core_properties.author = "Nicholas Erup Larsen, Adriaan Van der Berg"
    for s in slides:
        page = deck.slides.add_slide(deck.slide_layouts[6])
        pic = page.shapes.add_picture(io.BytesIO(s["png"]), 0, 0, deck.slide_width, deck.slide_height)
        pic.name = s["title"]
        pic._element.nvPicPr.cNvPr.set("descr", s["title"])
        page.notes_slide.notes_text_frame.text = s["notes"]
    deck.save(HERE / "slides.pptx")


def verify(slides, qa):
    """Read both files back and compare every page and slide with its web capture."""

    from pptx import Presentation
    web = [Image.open(io.BytesIO(s["png"])).convert("RGB") for s in slides]
    pdf, deck, ok = pymupdf.open(HERE / "slides.pdf"), Presentation(HERE / "slides.pptx"), True
    print(f"web {len(web)} sections, PDF {len(pdf)} pages, PPTX {len(deck.slides)} slides")
    ok &= len(web) == len(pdf) == len(deck.slides)
    for n, (w, pg, sl, s) in enumerate(zip(web, pdf, deck.slides, slides), 1):
        r = pg.rect
        px = pg.get_pixmap(matrix=pymupdf.Matrix(w.width / r.width, w.height / r.height))
        im = Image.frombytes("RGB", (px.width, px.height), px.samples).resize(w.size)
        a, c = (np.asarray(x.resize((640, 360), Image.BOX), float) for x in (w, im))
        diff = np.abs(a - c).mean() / 255
        pic = sl.shapes[0]
        same = pic.image.blob == s["png"]
        full = (pic.left, pic.top, pic.width, pic.height) == (0, 0, deck.slide_width, deck.slide_height)
        notes = sl.notes_slide.notes_text_frame.text == s["notes"] and bool(s["notes"])
        good = w.size == (2560, 1440) and abs(r.width - 960) < 1 and abs(r.height - 540) < 1 and diff < 0.01 and same and full and notes
        ok &= good
        print(f"{n:2} {'ok ' if good else 'BAD'} web {w.size} | pdf {r.width / 72:.3f}x{r.height / 72:.3f}in, mean diff {diff:.2%} | pptx pixels identical {same}, full bleed {full}, notes {notes} | {s['title']}")
        if qa:
            w.save(qa / f"web_{n:02}.png")
            im.save(qa / f"pdf_{n:02}.png")
            (qa / f"pptx_{n:02}.png").write_bytes(pic.image.blob)
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--qa", type=Path, help="also save every web, PDF and PPTX image here")
    qa = ap.parse_args().qa
    if qa:
        qa.mkdir(parents=True, exist_ok=True)
    slides, bad = capture()
    write_pptx(slides)
    ok = verify(slides, qa)
    print("overflow or clipping:", bad or "none")
    sys.exit(0 if ok and not bad else 1)
