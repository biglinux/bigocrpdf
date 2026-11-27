"""The child process ``image_pages`` starts for a TIFF, whose pages after the
first glycin does not read, and for a JPEG over the pixel budget, which glycin
cannot decode at a reduced scale.

It reads the image file from stdin, limits its own address space to the file
and the pixel budget, and writes to stdout either ``{"pages": N}`` or, for each
page asked, a JSON line (mode, size, scale) followed, unless only checking, by
the page's pixels, upright, in mode 1, L or RGB. A page past the pixel budget
ends it with status ``TOO_LARGE``; any other failure with status 1 and the
reason on stderr.

argv: the action (count, pages or check), the format (TIFF or JPEG), the pixel
budget, the first page and how many (-1: to the last), the box a page is reduced to fit (0 0 for
none), and the most pages a TIFF may have.
"""

import json
import os
import resource
import sys
from collections.abc import Iterator
from typing import BinaryIO, cast

from PIL import Image, ImageOps, JpegImagePlugin

TOO_LARGE = 3
# Room for the interpreter, and bytes per pixel of the largest page and the
# copies normalizing it makes: a float sample, its scaled copy and 8 bits.
_SLACK_BYTES = 64 << 20
_BYTES_PER_PIXEL = 16
_ORIENTATION = 0x0112


def main() -> None:
    action, image_format = sys.argv[1], sys.argv[2]
    max_pixels, first, count, fit_width, fit_height, max_pages = map(int, sys.argv[3:9])
    source = os.fdopen(0, "rb", closefd=False)
    _limit_address_space(os.fstat(0).st_size + _SLACK_BYTES + _BYTES_PER_PIXEL * max_pixels)
    # The budget is checked per page below; Pillow's own check is another limit.
    Image.MAX_IMAGE_PIXELS = None
    fit = (fit_width, fit_height) if fit_width and fit_height else None
    out = sys.stdout.buffer
    if action == "count":
        with Image.open(source, formats=["TIFF"]) as image:
            pages = _tiff_page_count(image, max_pages)
        out.write(json.dumps({"pages": pages}).encode() + b"\n")
        return
    read_pages = _tiff_pages if image_format == "TIFF" else _jpeg_page
    for page, scale in read_pages(source, max_pixels, fit, first, count, max_pages):
        with page:
            header = {"mode": page.mode, "size": page.size, "scale": scale}
            out.write(json.dumps(header).encode() + b"\n")
            if action == "pages":
                out.write(page.tobytes())
            out.flush()


def _limit_address_space(budget: int) -> None:
    with open("/proc/self/statm", encoding="ascii") as statm:
        address_space = int(statm.read().split()[0]) * os.sysconf("SC_PAGE_SIZE")
    limit = address_space + budget
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))


def _tiff_page_count(image: Image.Image, max_pages: int) -> int:
    pages = 1
    while True:
        try:
            image.seek(pages)
        except EOFError:
            return pages
        pages += 1
        if pages > max_pages:
            sys.exit(f"the TIFF has more than {max_pages} pages")


def _tiff_pages(
    source: BinaryIO,
    max_pixels: int,
    fit: tuple[int, int] | None,
    first: int,
    count: int,
    max_pages: int,
) -> Iterator[tuple[Image.Image, int]]:
    """Pages ``first`` on, ``count`` of them or, when ``count`` is -1, all."""
    with Image.open(source, formats=["TIFF"]) as image:
        index = first
        while count < 0 or index < first + count:
            if index >= max_pages:
                sys.exit(f"the TIFF has more than {max_pages} pages")
            try:
                image.seek(index)
            except EOFError:
                if count < 0:
                    return
                raise
            width, height = image.size
            if width * height > max_pixels:
                print(f"page {index + 1} has {width}x{height} pixels", file=sys.stderr)
                sys.exit(TOO_LARGE)
            yield _page(image, fit), 1
            index += 1


def _jpeg_page(
    source: BinaryIO,
    max_pixels: int,
    fit: tuple[int, int] | None,
    first: int,
    count: int,
    _max_pages: int,
) -> Iterator[tuple[Image.Image, int]]:
    # Importable: image_pages puts the package's root on sys.path.
    from bigocrpdf.utils.pdf_utils import open_jpeg_within

    if (first, count) != (0, 1):
        sys.exit("a JPEG has one page")
    reduced = max_pixels
    if fit is not None:
        with JpegImagePlugin.JpegImageFile(source) as header:
            width, height = header.size
            # ``fit`` boxes the page upright; these orientations store it on its side.
            on_side = header.getexif().get(_ORIENTATION, 1) in (5, 6, 7, 8)
        source.seek(0)
        divisor = divisor_covering(width, height, (fit[1], fit[0]) if on_side else fit)
        reduced = min(reduced, -(-width // divisor) * -(-height // divisor))
    try:
        image, scale = open_jpeg_within(source, reduced, reduced)
    except ValueError as error:
        print(error, file=sys.stderr)
        sys.exit(TOO_LARGE)
    with image:
        yield _page(image, fit), scale


def divisor_covering(width: int, height: int, fit: tuple[int, int]) -> int:
    """The largest of libjpeg's 8, 4 and 2 whose scale still covers the size
    a ``width`` x ``height`` page takes inside ``fit``; 1 when none does."""
    shrink = min(fit[0] / width, fit[1] / height, 1.0)
    for divisor in (8, 4, 2):
        if width // divisor >= width * shrink and height // divisor >= height * shrink:
            return divisor
    return 1


def _page(image: Image.Image, fit: tuple[int, int] | None) -> Image.Image:
    """The loaded page upright, in mode 1, L or RGB, within ``fit``."""
    image.load()
    # Pillow turns some TIFFs by their orientation as it loads them, and then
    # drops the tag: a page still carrying it has not been turned.
    if image.getexif().get(_ORIENTATION, 1) != 1:
        with ImageOps.exif_transpose(image) as upright:
            page = as_page_mode(upright)
    else:
        page = as_page_mode(image)
    if fit is None:
        return page
    if page.mode == "1":
        with page:
            page = page.convert("L")
    page.thumbnail(fit, Image.Resampling.LANCZOS)
    return page


def as_page_mode(image: Image.Image) -> Image.Image:
    """A new image of ``image`` in mode 1, L or RGB, as a page shows it: wide
    samples scaled to 8 bits and transparency laid on white. Also the rule
    ``image_pages`` applies to what glycin decodes."""
    if image.mode in ("1", "L", "RGB"):
        return image.copy()
    if image.mode.startswith("I;16"):
        return _scaled(image, 65535)
    if image.mode in ("I", "F"):
        # The format names no range, and writers use each of these.
        _low, high = cast(tuple[float, float], image.getextrema())
        return _scaled(image, next((top for top in (1, 255, 65535) if high <= top), high))
    if image.has_transparency_data:
        gray = image.mode in ("LA", "La")
        mode = "L" if gray else "RGB"
        page = Image.new(mode, image.size, "white")
        with (
            image.convert("LA" if gray else "RGBA") as layered,
            layered.convert(mode) as color,
            layered.getchannel("A") as alpha,
        ):
            page.paste(color, mask=alpha)
        return page
    return image.convert("RGB")


def _scaled(image: Image.Image, full_scale: float) -> Image.Image:
    """``image``'s samples from 0..``full_scale`` to 8-bit gray, rounded."""
    factor = 255 / full_scale
    with image.point(lambda value: value * factor + 0.5) as scaled:
        return scaled.convert("L")


if __name__ == "__main__":
    main()
