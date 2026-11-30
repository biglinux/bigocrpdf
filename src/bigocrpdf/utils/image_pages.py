"""Image files a person gives the app, outside any PDF, read as pages, and the
PDF pages made of them.

A file is opened once and held to the format its extension names: a file
holding another format is refused. The confined decoding process
(``decoding_child``) decodes it, its memory and CPU time limited; nothing here
decodes an image. A TIFF makes one page per page it holds, at most the OCR
page limit; any other format one page, its further frames being animation.
Pages come upright, in mode 1, L or RGB, one at a time. Any decoder failure,
limit or timeout is an ``UnreadableImageError``. Decoding blocks: never call
this on the GTK main loop.
"""

import os
import stat
import threading
from collections.abc import Callable, Iterator
from io import BytesIO
from typing import Any, Self

import pikepdf
from PIL import Image, TiffImagePlugin

from bigocrpdf.services.ocr.config import DEFAULT_MAX_IMAGE_MEGAPIXELS, DEFAULT_MAX_PDF_PAGES
from bigocrpdf.utils.decoding_process import DecodingProcess, Frame, ImageDecodeError
from bigocrpdf.utils.logger import logger

# The Pillow format each extension names.
_FORMATS = {
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".jpe": "JPEG",
    ".jfif": "JPEG",
    ".png": "PNG",
    ".webp": "WEBP",
    ".gif": "GIF",
    ".bmp": "BMP",
    ".avif": "AVIF",
    ".tif": "TIFF",
    ".tiff": "TIFF",
    ".pbm": "PPM",
    ".pgm": "PPM",
    ".ppm": "PPM",
    ".pnm": "PPM",
}
_PAGE_MODES = ("1", "L", "RGB")
_REENCODED_JPEG_QUALITY = 92

# Every image file the app reads: image OCR takes them all, the queue and the
# editor those pdf_utils.IMAGE_EXTENSIONS names.
IMAGE_FILE_EXTENSIONS = tuple(_FORMATS)

MAX_PAGE_PIXELS = DEFAULT_MAX_IMAGE_MEGAPIXELS * 1_000_000

# Exif orientations a page draws by turning the stored JPEG: the matrix that
# puts the unit square holding the stored pixels upright on a width x height page.
_TURNS: dict[int, Callable[[float, float], tuple[float, ...]]] = {
    1: lambda width, height: (width, 0, 0, height, 0, 0),
    3: lambda width, height: (-width, 0, 0, -height, width, height),
    6: lambda width, height: (0, -height, width, 0, 0, height),
    8: lambda width, height: (0, height, -width, 0, width, 0),
}
_DCT_COLOR_SPACES = {"L": "/DeviceGray", "RGB": "/DeviceRGB", "CMYK": "/DeviceCMYK"}
# The largest side a JPEG frame header can state.
_MAX_JPEG_SIDE = 65535


class UnreadableImageError(ValueError):
    """An image file the decoders refused: its name, content, a limit or the timeout."""


class ImageTooLargeError(UnreadableImageError):
    """A page past the pixel budget that its format cannot decode reduced."""


class UnreadableImagesError(ValueError):
    """Images that could not be read, so no PDF was made of them."""

    def __init__(self, paths: list[str]) -> None:
        super().__init__(
            "Could not read image(s): " + ", ".join(os.path.basename(path) for path in paths)
        )
        self.paths = paths


class ImageFile:
    """An image file, opened once: every decode reads the file opened here,
    in one decoding process, ended by ``close``.

    ``name`` is the name whose extension names the format, when ``path`` is
    not it, as for a private copy of the file. A set ``cancel_event`` ends a
    decode in progress with InterruptedError.
    """

    def __init__(
        self, path: str, name: str | None = None, cancel_event: threading.Event | None = None
    ) -> None:
        self.name = name or path
        image_format = _FORMATS.get(os.path.splitext(self.name)[1].lower())
        if image_format is None:
            raise UnreadableImageError(f"{os.path.basename(self.name)} names no image format")
        self.format = image_format
        try:
            self._fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NONBLOCK)
        except OSError as error:
            raise UnreadableImageError(str(error)) from error
        if not stat.S_ISREG(os.fstat(self._fd).st_mode):
            os.close(self._fd)
            raise UnreadableImageError(f"{self.name} is not a regular file")
        self._process = DecodingProcess(cancel_event)
        self._layout_header: dict[str, Any] | None = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.close()

    def close(self) -> None:
        self._process.close()
        os.close(self._fd)

    def page_count(self) -> int:
        """The pages the file makes, after reading its header."""
        return self._layout()["pages"]

    def first_page_size(self) -> tuple[int, int]:
        """The first page's size in pixels as it is shown, from the file's header."""
        width, height = self._layout()["size"]
        return width, height

    def _layout(self) -> dict[str, Any]:
        if self._layout_header is None:
            self._layout_header = self._frame("count", 0, None, 0).header
        return self._layout_header

    def pages(
        self,
        max_pixels: float,
        fit: tuple[int, int] | None = None,
        first: int = 0,
        count: int = -1,
    ) -> Iterator[Image.Image]:
        """The pages from ``first`` (0-based), ``count`` of them or, at -1,
        all; each is closed when the next is asked for. A page past
        ``max_pixels`` is refused, except a JPEG's, decoded at the largest
        1/2, 1/4 or 1/8 scale within it. ``fit`` reduces each page to fit
        that box, keeping its proportions."""
        for frame in self._frames("pages", max_pixels, fit, first, count):
            with frame.image() as page:
                yield page

    def page(
        self, index: int, max_pixels: float, fit: tuple[int, int] | None = None
    ) -> Image.Image:
        """Page ``index`` (0-based) as ``pages`` reads it, for the caller to close."""
        return self._frame("pages", max_pixels, fit, index).image()

    def write_pdf_pages(self, folder: str, number: int) -> list[str]:
        """Write each page as a one-page PDF in ``folder``, named from
        ``number`` on, and return their paths. A page takes the size the
        resolution the file states gives it, or one point per pixel when it
        states none, of the page as decoded within ``MAX_PAGE_PIXELS``.

        A JPEG that a PDF draws as stored, turned by the matrix, keeps the
        data a decoder reads, without its metadata. Other pages are stored
        losslessly, bilevel ones as CCITT G4, except color pages stored
        lossily already, stored as JPEG again.
        """
        if self.format == "JPEG":
            path = os.path.join(folder, f"{number}.pdf")
            frame = self._frame("jpeg", MAX_PAGE_PIXELS, None, 0)
            if frame.header["stored"] is not None:
                _write_stored_jpeg(path, frame.header["stored"], bytes(frame.body), self.name)
                return [path]
        paths = []
        for frame in self._frames("pages", MAX_PAGE_PIXELS, None, 0, -1):
            path = os.path.join(folder, f"{number + len(paths)}.pdf")
            with frame.image() as page:
                points = _page_points(page.size, frame.header.get("dpi"), frame.header.get("scale"))
                _write_decoded_page(page, frame.header.get("lossy") is True, path, points)
            paths.append(path)
        return paths

    def _frame(
        self, action: str, max_pixels: float, fit: tuple[int, int] | None, index: int
    ) -> Frame:
        """The one frame the decoding process answers ``action`` with, on page ``index``."""
        try:
            [frame] = self._frames(action, max_pixels, fit, index, 1)
        except UnreadableImageError:
            raise
        except ValueError as error:  # an answer of more or fewer frames than one
            raise UnreadableImageError(f"{self.name}: {error}") from error
        return frame

    def _frames(
        self,
        action: str,
        max_pixels: float,
        fit: tuple[int, int] | None,
        first: int,
        count: int,
    ) -> Iterator[Frame]:
        """Each frame the decoding process answers ``action`` with, on this file."""
        fields = {
            "kind": "file",
            "action": action,
            "format": self.format,
            "max_pixels": int(max_pixels),
            "first": first,
            "count": count,
            "fit": fit,
            "max_pages": DEFAULT_MAX_PDF_PAGES,
        }
        try:
            yield from self._process.frames(fields, self._fd, _PAGE_MODES)
        except ImageDecodeError as error:
            refused = ImageTooLargeError if error.too_large else UnreadableImageError
            raise refused(f"{self.name}: {error}") from error


def _write_stored_jpeg(path: str, stored: Any, data: bytes, name: str) -> None:
    """The page drawing a JPEG's ``data`` as stored, as the decoding process
    described it in ``stored``; refused unless it describes such a page."""
    malformed = UnreadableImageError(f"{name}: a malformed description of its JPEG data")
    try:
        mode, size, page, adobe = stored["mode"], stored["size"], stored["page"], stored["adobe"]
        turn = _TURNS[stored["orientation"]]
        sides = [*size, *page]
    except (KeyError, TypeError) as error:
        raise malformed from error
    if not (
        mode in _DCT_COLOR_SPACES
        and type(adobe) is bool
        and len(size) == len(page) == 2
        and all(type(side) is int and 0 < side <= _MAX_JPEG_SIDE for side in sides)
        and page[0] * page[1] <= MAX_PAGE_PIXELS
    ):
        raise malformed
    keys: dict[str, Any] = {
        "/Width": size[0],
        "/Height": size[1],
        "/ColorSpace": pikepdf.Name(_DCT_COLOR_SPACES[mode]),
        "/BitsPerComponent": 8,
        "/Filter": pikepdf.Name.DCTDecode,
    }
    if mode == "CMYK" and adobe:
        # Adobe applications store CMYK JPEGs inverted.
        keys["/Decode"] = pikepdf.Array([1, 0] * 4)
    dpi = stored.get("dpi")
    if _stated_dpi(dpi) is None:
        # One point a pixel of the photo as decoded within the page budget.
        points = _page_points((page[0], page[1]), None, None)
    else:
        # The whole photo at its resolution, as shown: a decoded size is rounded up.
        shown = (size[1], size[0]) if stored["orientation"] in (6, 8) else (size[0], size[1])
        points = _page_points(shown, dpi, 1)
    _write_page_pdf(path, points, data, keys, turn(*points))


def _stated_dpi(dpi: Any) -> tuple[float, float] | None:
    """The resolution across and down a file states, when usable."""
    if not (
        isinstance(dpi, list)
        and len(dpi) == 2
        # Writers that state no resolution often store 1 (Pillow's TIFF default).
        and all(type(value) in (int, float) and 20 <= value <= 100_000 for value in dpi)
    ):
        return None
    # PNG states pixels a metre: 300 dpi reads back as 299.9994.
    return round(dpi[0], 1), round(dpi[1], 1)


def _page_points(pixels: tuple[int, int], dpi: Any, scale: Any) -> tuple[float, float]:
    """A page's size in points: its pixels at the resolution ``dpi`` the file
    states, of an image decoded at 1/``scale``; one point a pixel when it
    states no usable resolution."""
    stated = _stated_dpi(dpi)
    if stated is None:
        return float(pixels[0]), float(pixels[1])
    factor = 72 * (scale if type(scale) is int and scale > 0 else 1)
    (width, height), (across, down) = pixels, stated
    return round(width * factor / across, 3), round(height * factor / down, 3)


def _write_decoded_page(
    page: Image.Image, stored_lossily: bool, path: str, points: tuple[float, float]
) -> None:
    if page.mode == "L" and not any(page.histogram()[1:255]):
        with page.convert("1", dither=Image.Dither.NONE) as bilevel:
            data, keys = _ccitt_g4(bilevel)
    elif page.mode == "1":
        data, keys = _ccitt_g4(page)
    elif page.mode == "RGB" and stored_lossily:
        buffer = BytesIO()
        page.save(buffer, "JPEG", quality=_REENCODED_JPEG_QUALITY)
        data = buffer.getvalue()
        keys = {
            "/ColorSpace": pikepdf.Name.DeviceRGB,
            "/BitsPerComponent": 8,
            "/Filter": pikepdf.Name.DCTDecode,
        }
    else:
        data, keys = _flate_with_png_predictor(page)
    width, height = page.size
    keys |= {"/Width": width, "/Height": height}
    _write_page_pdf(path, points, data, keys, (points[0], 0, 0, points[1], 0, 0))


def _ccitt_g4(page: Image.Image) -> tuple[bytes, dict[str, Any]]:
    """A mode 1 page as CCITT G4 data, encoded by libtiff in one strip."""
    buffer = BytesIO()
    page.save(buffer, "TIFF", compression="group4", strip_size=-(-page.width // 8) * page.height)
    with Image.open(buffer, formats=["TIFF"]) as tiff:
        assert isinstance(tiff, TiffImagePlugin.TiffImageFile)
        (offset,), (length,) = tiff.tag_v2[273], tiff.tag_v2[279]
    data = buffer.getbuffer()[offset : offset + length].tobytes()
    # Pillow writes mode 1 with ones for white, as its own PDF writer reads it.
    parameters = pikepdf.Dictionary(K=-1, BlackIs1=True, Columns=page.width, Rows=page.height)
    return data, {
        "/ColorSpace": pikepdf.Name.DeviceGray,
        "/BitsPerComponent": 1,
        "/Filter": pikepdf.Name.CCITTFaxDecode,
        "/DecodeParms": parameters,
    }


def _flate_with_png_predictor(page: Image.Image) -> tuple[bytes, dict[str, Any]]:
    """A mode L or RGB page as Flate data with PNG row filters: the image
    data of the PNG Pillow writes, which picks a filter per row."""
    buffer = BytesIO()
    page.save(buffer, "PNG")
    png = buffer.getvalue()
    data = bytearray()
    position = 8
    while position < len(png):
        length = int.from_bytes(png[position : position + 4], "big")
        if png[position + 4 : position + 8] == b"IDAT":
            data += png[position + 8 : position + 8 + length]
        position += 12 + length
    colors = 1 if page.mode == "L" else 3
    parameters = pikepdf.Dictionary(
        Predictor=15, Colors=colors, BitsPerComponent=8, Columns=page.width
    )
    return bytes(data), {
        "/ColorSpace": pikepdf.Name.DeviceGray if colors == 1 else pikepdf.Name.DeviceRGB,
        "/BitsPerComponent": 8,
        "/Filter": pikepdf.Name.FlateDecode,
        "/DecodeParms": parameters,
    }


def _write_page_pdf(
    path: str,
    size: tuple[float, float],
    data: bytes,
    image_keys: dict[str, Any],
    placement: tuple[float, ...],
) -> None:
    """A one-page PDF of ``size`` points drawing ``data``, an image stream
    already encoded as ``image_keys`` says, through ``placement``. The page
    takes the image's size whatever it is: past the 3 to 14400 units that
    PDF readers are asked to support, as a long screenshot or a tiny icon is."""
    with pikepdf.new() as pdf:
        image = pdf.make_stream(data, Type=pikepdf.Name.XObject, Subtype=pikepdf.Name.Image)
        for key, value in image_keys.items():
            image[key] = value
        matrix = " ".join(map(str, placement))
        page = pikepdf.Dictionary(
            Type=pikepdf.Name.Page,
            MediaBox=pikepdf.Array([0, 0, *size]),
            Resources=pikepdf.Dictionary(XObject=pikepdf.Dictionary(Im0=image)),
            Contents=pdf.make_stream(f"q {matrix} cm /Im0 Do Q".encode()),
        )
        pdf.pages.append(pikepdf.Page(page))
        pdf.save(path)


def images_to_pdf(
    image_paths: list[str],
    cancel_event: threading.Event | None = None,
) -> str:
    """Make one PDF of every page of every image, in order, in a tracked
    temporary file, and return its path.

    Each page is written to its own PDF in a temporary folder before the next
    is decoded, and qpdf joins them reading one at a time, so memory follows
    the largest page rather than the sum.

    Args:
        image_paths: The image files.
        cancel_event: Once set, the conversion stops with InterruptedError.

    Raises:
        UnreadableImagesError: Images that could not be read; no PDF is written then.
        ValueError: No image paths.
        RuntimeError: qpdf could not join the pages.
        OSError: A page could not be written.
        InterruptedError: ``cancel_event`` was set.
    """
    from bigocrpdf.utils.temp_manager import mkdtemp, mkstemp, remove_dir, remove_file

    if not image_paths:
        raise ValueError("No image paths provided")

    page_folder = mkdtemp(prefix="bigocr_pages_")
    try:
        page_files: list[str] = []
        unreadable: list[str] = []
        for path in image_paths:
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("image conversion cancelled")
            try:
                with ImageFile(path, cancel_event=cancel_event) as image:
                    page_files += image.write_pdf_pages(page_folder, len(page_files))
            except UnreadableImageError as error:
                logger.warning(f"Could not read the image {path}: {error}")
                unreadable.append(path)
        if unreadable:
            raise UnreadableImagesError(unreadable)

        # A fixed name: an image's own name can be too long for the temporary one.
        fd, output_path = mkstemp(prefix="bigocr_images_", suffix=".pdf")
        os.close(fd)
        try:
            pikepdf.Job(["qpdf", "--empty", "--pages", *page_files, "--", output_path]).run()
        except (OSError, pikepdf.PdfError) as error:
            remove_file(output_path)
            raise RuntimeError(f"Failed to create PDF from images: {error}") from error
    finally:
        remove_dir(page_folder)

    logger.info(f"Created PDF from {len(image_paths)} image(s): {output_path}")
    return output_path
