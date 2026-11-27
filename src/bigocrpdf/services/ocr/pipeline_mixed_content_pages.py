"""Page-level helpers for mixed-content PDF OCR."""

import re

from bigocrpdf.services.ocr.pdf_extractor import (
    ImagePosition,
    PdfImageInfo,
)

_MULTI_BLANK_RE = re.compile(r"\n{4,}")


def _try_join_line(para: str, stripped_next: str) -> str | None:
    """Try joining next line to current paragraph via hyphen or mid-sentence.

    Returns the joined string, or None if lines should not be joined.
    """
    para_end = para.rstrip()
    if not para_end or not stripped_next:
        return None

    # Hyphenated word break
    if (
        para_end.endswith("-")
        and len(para_end) > 1
        and para_end[-2].isalpha()
        and stripped_next[0].islower()
    ):
        return para_end[:-1] + stripped_next

    # Mid-sentence continuation
    last_ch = para_end[-1]
    if (last_ch.isalpha() or last_ch == ",") and stripped_next[0].islower():
        return para_end + " " + stripped_next

    return None


def _reflow_text(text: str) -> str:
    """Conservative reflow: join only mid-sentence continuations."""
    lines = text.split("\n")
    reflowed: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            reflowed.append("")
            i += 1
            continue

        para = line.rstrip()
        i += 1
        while i < len(lines):
            if not lines[i].strip():
                break
            joined = _try_join_line(para, lines[i].strip())
            if joined is None:
                break
            para = joined
            i += 1

        reflowed.append(para)

    return _MULTI_BLANK_RE.sub("\n\n\n", "\n".join(reflowed))


def _mixed_render_candidates(
    pdf_scan,
    image_positions: dict,
    pdfimages_map: dict[int, list[PdfImageInfo]],
    render_only_pages: set[int],
    max_image_megapixels: float,
) -> set[int]:
    render_candidates = (set(pdfimages_map.keys()) - set(image_positions.keys())) | (
        render_only_pages & set(image_positions.keys())
    )
    # Decoding an image this large takes gigabytes; poppler renders it in budget.
    if max_image_megapixels > 0:
        render_candidates |= {
            page_num
            for page_num, images in pdfimages_map.items()
            if any(
                image.width * image.height > max_image_megapixels * 1_000_000 for image in images
            )
        }
    for page_num, images in image_positions.items():
        if len(images) < 2 or page_num in render_candidates:
            continue
        if _has_overlapping_full_page_images(pdf_scan.pages[page_num - 1], images):
            render_candidates.add(page_num)
    return render_candidates


def _has_overlapping_full_page_images(page, images: list[ImagePosition]) -> bool:
    mediabox = page.mediabox
    page_area = (float(mediabox[2]) - float(mediabox[0])) * (
        float(mediabox[3]) - float(mediabox[1])
    )
    if page_area <= 0:
        return False
    return sum(1 for image in images if (image.width * image.height) / page_area > 0.5) >= 2


def omitted_pages(page_modifications: list[dict] | None) -> set[int]:
    """Source pages the output leaves out: deleted or excluded from OCR."""
    if not page_modifications:
        return set()
    return {
        page_num
        for mod in page_modifications
        if (page_num := mod.get("page_number"))
        and (mod.get("deleted") or not mod.get("included_for_ocr", True))
    }


def _mixed_progress_bands(
    render_pages: set[int],
    positioned_image_positions: dict,
) -> tuple[int, int]:
    n_render = len(render_pages) if render_pages else 0
    n_positioned = len(positioned_image_positions)
    n_total_ocr = n_render + n_positioned or 1
    render_band = int(80 * n_render / n_total_ocr)
    return render_band, 80 - render_band


def _pdf_page_size(page) -> tuple[float, float]:
    mediabox = page.mediabox
    return float(mediabox[2]) - float(mediabox[0]), float(mediabox[3]) - float(mediabox[1])
