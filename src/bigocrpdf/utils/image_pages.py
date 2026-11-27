"""Image files a person gives the app, outside any PDF, read as pages, and the
PDF pages made of them.

A file is opened once and held to the format its extension names: a file
holding another format is refused. glycin's sandboxed loaders decode it, except
a TIFF, whose pages after the first glycin does not read, and a JPEG over the
pixel budget, which glycin cannot decode at a reduced scale: those go to
``image_page_child`` in the Poppler tools' sandbox, its address space limited.
A TIFF makes one page per page it holds, at most the OCR page limit; any other
format one page, its further frames being animation. Pages come upright, in
mode 1, L or RGB, one at a time. Any decoder failure, limit or timeout is an
``UnreadableImageError``. Decoding blocks: never call this on the GTK main loop.
"""

import json
import os
import select
import stat
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Generator, Iterator
from io import BytesIO
from typing import Any, Self

import gi
import pikepdf
from PIL import Image, JpegImagePlugin, TiffImagePlugin

import bigocrpdf
from bigocrpdf.constants import IMAGE_PAGE_DECODE_TIMEOUT_SECS
from bigocrpdf.services.ocr.config import DEFAULT_MAX_IMAGE_MEGAPIXELS, DEFAULT_MAX_PDF_PAGES
from bigocrpdf.utils.image_page_child import TOO_LARGE, as_page_mode, divisor_covering
from bigocrpdf.utils.logger import logger
from bigocrpdf.utils.pdf_utils import confined

gi.require_version("Gly", "2")
from gi.repository import Gio, GLib, Gly

# The format each extension names.
_FORMATS = {
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".jpe": "JPEG",
    ".jfif": "JPEG",
    ".png": "PNG",
    ".apng": "PNG",
    ".webp": "WEBP",
    ".gif": "GIF",
    ".bmp": "BMP",
    ".avif": "AVIF",
    ".tif": "TIFF",
    ".tiff": "TIFF",
    ".pbm": "PNM",
    ".pgm": "PNM",
    ".ppm": "PNM",
    ".pnm": "PNM",
}
# What glycin reports for each format it reads here.
_GLYCIN_MIME_TYPES = {
    "JPEG": frozenset({"image/jpeg"}),
    "PNG": frozenset({"image/png", "image/apng"}),
    "WEBP": frozenset({"image/webp"}),
    "GIF": frozenset({"image/gif"}),
    "BMP": frozenset({"image/bmp"}),
    "AVIF": frozenset({"image/avif"}),
    "PNM": frozenset(
        {
            "image/x-portable-bitmap",
            "image/x-portable-graymap",
            "image/x-portable-pixmap",
            "image/x-portable-anymap",
        }
    ),
}
# Formats whose color pages are stored as JPEG again: they were lossy already,
# and lossless storage would make the page many times their size.
_LOSSY_FORMATS = frozenset({"JPEG", "WEBP", "AVIF"})
_REENCODED_JPEG_QUALITY = 92

# Every image file the app reads: image OCR takes them all, the queue and the
# editor those pdf_utils.IMAGE_EXTENSIONS names.
IMAGE_FILE_EXTENSIONS = tuple(_FORMATS)

MAX_PAGE_PIXELS = DEFAULT_MAX_IMAGE_MEGAPIXELS * 1_000_000

_GLYCIN_FORMATS = (
    Gly.MemoryFormatSelection.G8
    | Gly.MemoryFormatSelection.G8A8
    | Gly.MemoryFormatSelection.R8G8B8
    | Gly.MemoryFormatSelection.R8G8B8A8
)
_GLYCIN_MODES = {
    Gly.MemoryFormat.G8: "L",
    Gly.MemoryFormat.G8A8: "LA",
    Gly.MemoryFormat.R8G8B8: "RGB",
    Gly.MemoryFormat.R8G8B8A8: "RGBA",
}

# The child imports the package from the directory holding it, bound read-only
# into the sandbox, whether that is site-packages or a source checkout.
_PACKAGE_ROOT = os.path.dirname(os.path.dirname(bigocrpdf.__file__))
_CHILD_BOOTSTRAP = (
    "import sys; sys.path.insert(0, sys.argv.pop(1)); "
    "from bigocrpdf.utils.image_page_child import main; main()"
)

# Exif orientations a page draws by turning the stored JPEG: the matrix that
# puts the unit square holding the stored pixels upright on a width x height page.
_TURNS: dict[int, Callable[[int, int], tuple[int, ...]]] = {
    1: lambda width, height: (width, 0, 0, height, 0, 0),
    3: lambda width, height: (-width, 0, 0, -height, width, height),
    6: lambda width, height: (0, -height, width, 0, 0, height),
    8: lambda width, height: (0, height, -width, 0, width, 0),
}
_DCT_COLOR_SPACES = {"L": "/DeviceGray", "RGB": "/DeviceRGB", "CMYK": "/DeviceCMYK"}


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
    """An image file, opened once: every decoder reads the file opened here.

    ``name`` is the name whose extension names the format, when ``path`` is
    not it, as for a private copy of the file.
    """

    def __init__(self, path: str, name: str | None = None) -> None:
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
        # Reopening this path reads the file opened above, whatever its name holds now.
        self._path = f"/proc/self/fd/{self._fd}"
        self._cancellable = Gio.Cancellable()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.close()

    def close(self) -> None:
        os.close(self._fd)

    def page_count(self) -> int:
        """The pages the file makes, after reading its header."""
        if self.format == "TIFF":
            [(header, _pixels)] = self._child("count", 0, None, 0, -1)
            return header["pages"]
        self._glycin_image()
        return 1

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
        for page in self._decoded_pages(max_pixels, fit, first, count):
            with page:
                yield page

    def page(
        self, index: int, max_pixels: float, fit: tuple[int, int] | None = None
    ) -> Image.Image:
        """Page ``index`` (0-based) as ``pages`` reads it, for the caller to close."""
        pages = self._decoded_pages(max_pixels, fit, index, 1)
        try:
            return next(pages)
        finally:
            pages.close()

    def _decoded_pages(
        self, max_pixels: float, fit: tuple[int, int] | None, first: int, count: int
    ) -> Generator[Image.Image, None, None]:
        if self.format == "TIFF":
            for header, pixels in self._child_replies("pages", max_pixels, fit, first, count):
                yield Image.frombytes(header["mode"], tuple(header["size"]), pixels)
            return
        if first != 0 or count == 0:
            raise UnreadableImageError(f"{self.name} has one page")
        image = self._glycin_image()
        width, height = image.get_width(), image.get_height()
        # glycin decodes whole: a JPEG decodes reduced in the child when the
        # budget asks for it, or when a thumbnail needs a quarter of it at most.
        reduced = fit is not None and divisor_covering(width, height, fit) >= 4
        if self.format == "JPEG" and (width * height > max_pixels or reduced):
            [(header, pixels)] = self._child("pages", max_pixels, fit, 0, 1)
            yield Image.frombytes(header["mode"], tuple(header["size"]), pixels)
            return
        yield self._glycin_page(image, max_pixels, fit)

    def write_pdf_pages(self, folder: str, number: int) -> list[str]:
        """Write each page as a one-page PDF in ``folder``, named from
        ``number`` on, and return their paths. A page is one point per pixel
        of the page as decoded within ``MAX_PAGE_PIXELS``.

        A JPEG that a PDF draws as stored, turned by the matrix, keeps its own
        data. Other pages are stored losslessly, bilevel ones as CCITT G4,
        except color pages of a lossy format, stored as JPEG again.
        """
        if self.format == "JPEG":
            path = os.path.join(folder, f"{number}.pdf")
            if self._write_jpeg_as_stored(path):
                return [path]
        paths = []
        for page in self.pages(MAX_PAGE_PIXELS):
            path = os.path.join(folder, f"{number + len(paths)}.pdf")
            _write_decoded_page(page, self.format in _LOSSY_FORMATS, path)
            paths.append(path)
        return paths

    def _write_jpeg_as_stored(self, path: str) -> bool:
        """Write the page drawing the JPEG's own data, after decoding it once
        to know it reads; False when a PDF cannot draw it so: a mirrored
        orientation, or a sample depth or color model the DCT filter lacks."""
        image = self._glycin_image()
        turn = _TURNS.get(image.get_transformation_orientation())
        if turn is None:
            return False
        with open(self._path, "rb") as source:
            data = source.read()
        try:
            with JpegImagePlugin.JpegImageFile(BytesIO(data)) as header:
                mode, bits, stored_size = header.mode, header.bits, header.size
                adobe = "adobe" in header.info
        except (OSError, SyntaxError, ValueError) as error:
            # glycin reads more JPEG variants than Pillow parses: decode those.
            logger.info(f"Decoding {self.name}, whose header Pillow does not read: {error}")
            return False
        if mode not in _DCT_COLOR_SPACES or bits != 8:
            return False
        if image.get_width() * image.get_height() <= MAX_PAGE_PIXELS:
            frame = self._next_glycin_frame(image)
            size = frame.get_width(), frame.get_height()
        else:
            [(decoded, _pixels)] = self._child("check", MAX_PAGE_PIXELS, None, 0, 1)
            size = tuple(decoded["size"])
        keys: dict[str, Any] = {
            "/Width": stored_size[0],
            "/Height": stored_size[1],
            "/ColorSpace": pikepdf.Name(_DCT_COLOR_SPACES[mode]),
            "/BitsPerComponent": 8,
            "/Filter": pikepdf.Name.DCTDecode,
        }
        if mode == "CMYK" and adobe:
            # Adobe applications store CMYK JPEGs inverted.
            keys["/Decode"] = pikepdf.Array([1, 0] * 4)
        _write_page_pdf(path, size, data, keys, turn(*size))
        return True

    def _glycin_image(self) -> Gly.Image:
        """The file's header as glycin reads it in its sandbox, refused when it
        holds another format than the extension names."""
        loader = Gly.Loader.new(Gio.File.new_for_path(self._path))
        loader.set_accepted_memory_formats(_GLYCIN_FORMATS)
        loader.props.cancellable = self._cancellable
        image = self._within_deadline(loader.load)
        mime_type = image.get_mime_type()
        if mime_type not in _GLYCIN_MIME_TYPES[self.format]:
            raise UnreadableImageError(f"{self.name} holds {mime_type}, not {self.format}")
        return image

    def _next_glycin_frame(self, image: Gly.Image) -> Gly.Frame:
        return self._within_deadline(image.next_frame)

    def _glycin_page(
        self, image: Gly.Image, max_pixels: float, fit: tuple[int, int] | None
    ) -> Image.Image:
        if image.get_width() * image.get_height() > max_pixels:
            raise ImageTooLargeError(
                f"{self.name} has {image.get_width()}x{image.get_height()} pixels"
            )
        frame = self._next_glycin_frame(image)
        size = frame.get_width(), frame.get_height()
        if size[0] * size[1] > max_pixels:
            raise ImageTooLargeError(f"{self.name} decodes to {size[0]}x{size[1]} pixels")
        mode = _GLYCIN_MODES[frame.get_memory_format()]
        pixels = frame.get_buf_bytes().get_data()
        page = Image.frombuffer(mode, size, pixels, "raw", mode, frame.get_stride(), 1)
        if mode in ("LA", "RGBA"):
            with page:
                page = as_page_mode(page)
        if fit is not None:
            page.thumbnail(fit, Image.Resampling.LANCZOS)
        return page

    def _within_deadline[T](self, call: Callable[[], T]) -> T:
        deadline = threading.Timer(IMAGE_PAGE_DECODE_TIMEOUT_SECS, self._cancellable.cancel)
        deadline.daemon = True
        deadline.start()
        try:
            return call()
        except GLib.Error as error:
            raise UnreadableImageError(f"{self.name}: {error.message}") from error
        finally:
            deadline.cancel()

    def _child(
        self,
        action: str,
        max_pixels: float,
        fit: tuple[int, int] | None,
        first: int,
        count: int,
    ) -> list[tuple[dict[str, Any], bytearray]]:
        """Every reply of ``image_page_child`` to ``action``; see ``_child_replies``."""
        return list(self._child_replies(action, max_pixels, fit, first, count))

    def _child_replies(
        self,
        action: str,
        max_pixels: float,
        fit: tuple[int, int] | None,
        first: int,
        count: int,
    ) -> Iterator[tuple[dict[str, Any], bytearray]]:
        """Each header ``image_page_child`` writes for ``action``, with the
        page's pixels for ``pages`` (none otherwise), as it writes them; the
        child ends once the caller stops asking."""
        fit_width, fit_height = fit or (0, 0)
        argv = [
            sys.executable,
            "-I",
            "-c",
            _CHILD_BOOTSTRAP,
            _PACKAGE_ROOT,
            action,
            self.format,
            *map(str, (int(max_pixels), first, count, fit_width, fit_height)),
            str(DEFAULT_MAX_PDF_PAGES),
        ]
        with (
            open(self._path, "rb") as source,
            tempfile.TemporaryFile() as errors,
            subprocess.Popen(
                confined(argv, read=[_PACKAGE_ROOT]),
                stdin=source,
                stdout=subprocess.PIPE,
                stderr=errors,
            ) as child,
        ):
            output = _ChildOutput(child, self.name)
            try:
                while (line := output.read_line()) is not None:
                    header = json.loads(line)
                    pixels = output.read_exact(_pixel_bytes(header) if action == "pages" else 0)
                    yield header, pixels
                status = output.wait()
            finally:
                if child.poll() is None:
                    child.kill()
            errors.seek(0)
            reason = errors.read().decode("utf-8", "replace").strip().splitlines()
        cause = f"{self.name}: {reason[-1] if reason else f'status {status}'}"
        if status == TOO_LARGE:
            raise ImageTooLargeError(cause)
        if status:
            raise UnreadableImageError(cause)


class _ChildOutput:
    """The child's stdout, each page read within the decode deadline."""

    def __init__(self, child: subprocess.Popen[bytes], name: str) -> None:
        assert child.stdout is not None
        self._child = child
        self._fd = child.stdout.fileno()
        self._name = name
        self._buffer = bytearray()
        self._deadline = 0.0

    def read_line(self) -> bytes | None:
        """The next header line, or None once the child closed its output."""
        self._deadline = time.monotonic() + IMAGE_PAGE_DECODE_TIMEOUT_SECS
        while (end := self._buffer.find(b"\n")) < 0:
            if not self._fill():
                if self._buffer:
                    raise UnreadableImageError(f"{self._name}: the decoder output ended early")
                return None
        line = bytes(self._buffer[:end])
        del self._buffer[: end + 1]
        return line

    def read_exact(self, size: int) -> bytearray:
        while len(self._buffer) < size:
            if not self._fill():
                raise UnreadableImageError(f"{self._name}: the decoder output ended early")
        data = self._buffer[:size]
        del self._buffer[:size]
        return data

    def wait(self) -> int:
        try:
            return self._child.wait(timeout=max(0.0, self._deadline - time.monotonic()))
        except subprocess.TimeoutExpired as error:
            raise self._timed_out() from error

    def _fill(self) -> bool:
        remaining = self._deadline - time.monotonic()
        if remaining <= 0 or not select.select([self._fd], [], [], remaining)[0]:
            raise self._timed_out()
        chunk = os.read(self._fd, 1 << 20)
        self._buffer += chunk
        return bool(chunk)

    def _timed_out(self) -> UnreadableImageError:
        return UnreadableImageError(
            f"{self._name}: a page took over {IMAGE_PAGE_DECODE_TIMEOUT_SECS} s to decode"
        )


def _pixel_bytes(header: dict[str, Any]) -> int:
    width, height = header["size"]
    if header["mode"] == "1":
        return -(-width // 8) * height
    return width * height * {"L": 1, "RGB": 3}[header["mode"]]


def _write_decoded_page(page: Image.Image, lossy_format: bool, path: str) -> None:
    if page.mode == "L" and not any(page.histogram()[1:255]):
        with page.convert("1", dither=Image.Dither.NONE) as bilevel:
            data, keys = _ccitt_g4(bilevel)
    elif page.mode == "1":
        data, keys = _ccitt_g4(page)
    elif page.mode == "RGB" and lossy_format:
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
    _write_page_pdf(path, page.size, data, keys, (width, 0, 0, height, 0, 0))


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
    size: tuple[int, int],
    data: bytes,
    image_keys: dict[str, Any],
    placement: tuple[int, ...],
) -> None:
    """A one-page PDF of ``size`` points drawing ``data``, an image stream
    already encoded as ``image_keys`` says, through ``placement``."""
    with pikepdf.new() as pdf:
        image = pdf.make_stream(data, Type=pikepdf.Name.XObject, Subtype=pikepdf.Name.Image)
        for key, value in image_keys.items():
            image[key] = value
        page = pdf.add_blank_page(page_size=size)
        page.Resources = pikepdf.Dictionary(XObject=pikepdf.Dictionary(Im0=image))
        matrix = " ".join(map(str, placement))
        page.Contents = pdf.make_stream(f"q {matrix} cm /Im0 Do Q".encode())
        pdf.save(path)


def images_to_pdf(image_paths: list[str], output_path: str | None = None) -> str:
    """Make one PDF of every page of every image, in order, and return its path.

    Each page is written to its own PDF in a temporary folder before the next
    is decoded, and qpdf joins them reading one at a time, so memory follows
    the largest page rather than the sum.

    Args:
        image_paths: The image files.
        output_path: Where to write; None makes a tracked temporary file.

    Raises:
        UnreadableImagesError: Images that could not be read; no PDF is written then.
        ValueError: No image paths.
        RuntimeError: qpdf could not join the pages.
        OSError: A page could not be written.
    """
    from bigocrpdf.utils.temp_manager import mkdtemp, mkstemp, remove_dir, remove_file

    if not image_paths:
        raise ValueError("No image paths provided")

    page_folder = mkdtemp(
        prefix="bigocr_pages_",
        needed_bytes=sum(os.path.getsize(path) for path in image_paths if os.path.isfile(path)),
    )
    try:
        page_files: list[str] = []
        unreadable: list[str] = []
        for path in image_paths:
            try:
                with ImageFile(path) as image:
                    page_files += image.write_pdf_pages(page_folder, len(page_files))
            except UnreadableImageError as error:
                logger.warning(f"Could not read the image {path}: {error}")
                unreadable.append(path)
        if unreadable:
            raise UnreadableImagesError(unreadable)

        owns_output = output_path is None
        if output_path is None:
            # A fixed name: an image's own name can be too long for the temporary one.
            fd, output_path = mkstemp(prefix="bigocr_images_", suffix=".pdf")
            os.close(fd)
        try:
            pikepdf.Job(["qpdf", "--empty", "--pages", *page_files, "--", output_path]).run()
        except (OSError, pikepdf.PdfError) as error:
            if owns_output:
                remove_file(output_path)
            raise RuntimeError(f"Failed to create PDF from images: {error}") from error
    finally:
        remove_dir(page_folder)

    logger.info(f"Created PDF from {len(image_paths)} image(s): {output_path}")
    return output_path
