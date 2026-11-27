"""PDF page counts, metadata and page rendering through Poppler, and the
sandbox every Poppler tool reading a user's PDF runs in."""

import os
import shutil
import stat
import subprocess
import threading
from collections.abc import Iterable, Mapping
from functools import cache, lru_cache
from typing import TYPE_CHECKING, Any

from bigocrpdf.utils.logger import logger

if TYPE_CHECKING:
    from PIL import Image, JpegImagePlugin

# What a confined Poppler tool sees besides the files it is given: the system
# read-only, fonts, a private /tmp, and no network, IPC, other processes or
# home directory beyond the user's fonts (``_user_font_binds``).
_SANDBOX_PROFILE = (
    "--unshare-all",
    "--die-with-parent",
    "--new-session",
    "--clearenv",
    "--setenv",
    "LANG",
    "C.UTF-8",
    "--proc",
    "/proc",
    "--dev",
    "/dev",
    "--tmpfs",
    "/tmp",  # NOSONAR(S5443) a fresh tmpfs private to the sandbox, shared with nobody
    "--ro-bind-try",
    "/etc/fonts",
    "/etc/fonts",
    "--ro-bind-try",
    "/var/cache/fontconfig",
    "/var/cache/fontconfig",
)


# The host's top-level program and library directories, often merged-/usr links.
_TOP_LEVEL_ROOTS = ("/bin", "/sbin", "/lib", "/lib32", "/lib64")
# Where the system's programs and libraries live: bound read-only, so a
# tool found there needs no bind of its own.
_SYSTEM_ROOTS = ("/usr", "/nix/store", *_TOP_LEVEL_ROOTS)


@cache
def _system_binds() -> tuple[str, ...]:
    """The read-only system: /usr, the Nix store and the loader cache when
    they exist, and the host's top-level /bin, /sbin and /lib* as they are,
    merged-/usr links kept as links."""
    binds = ["--ro-bind-try", "/usr", "/usr", "--ro-bind-try", "/nix/store", "/nix/store"]
    binds += ["--ro-bind-try", "/etc/ld.so.cache", "/etc/ld.so.cache"]
    for path in _TOP_LEVEL_ROOTS:
        if os.path.islink(path):
            binds += ["--symlink", os.readlink(path), path]
        elif os.path.isdir(path):
            binds += ["--ro-bind", path, path]
    return tuple(binds)


@cache
def _user_font_binds() -> tuple[str, ...]:
    """HOME and the XDG base directories at the host's paths, so fontconfig
    resolves the user's fonts, settings and font cache as outside, with only
    those bound in, read-only: a PDF may name a font it does not embed."""
    home = os.path.expanduser("~")
    binds = ["--setenv", "HOME", home]
    base = {}
    for name, default in (
        ("XDG_DATA_HOME", ".local/share"),
        ("XDG_CONFIG_HOME", ".config"),
        ("XDG_CACHE_HOME", ".cache"),
    ):
        value = os.environ.get(name, "")
        base[name] = value if os.path.isabs(value) else os.path.join(home, default)
        binds += ["--setenv", name, base[name]]
    fonts = (
        os.path.join(base["XDG_DATA_HOME"], "fonts"),
        os.path.join(home, ".fonts"),
        os.path.join(base["XDG_CONFIG_HOME"], "fontconfig"),
        os.path.join(base["XDG_CACHE_HOME"], "fontconfig"),
    )
    # Where each would be as a plain directory: a link to anywhere else in the
    # home directory, or to the home directory or above it, is left out.
    plain = [os.path.join(os.path.realpath(os.path.dirname(f)), os.path.basename(f)) for f in fonts]
    real_home = os.path.realpath(home)
    for path in fonts:
        if not os.path.isdir(path):
            continue
        real = os.path.realpath(path)
        in_home = os.path.commonpath([real, real_home]) in (real, real_home)
        if in_home and not any(os.path.commonpath([real, p]) == p for p in plain):
            logger.warning(f"Not binding {path} into the PDF sandbox: it is {real}")
            continue
        binds += ["--ro-bind", real, path]
    return tuple(binds)


def _sandboxed(
    bwrap: str,
    tool: str,
    args: list[str],
    read: Iterable[str | os.PathLike[str]],
    write: Iterable[str | os.PathLike[str]],
    env: Mapping[str, str] | None = None,
) -> list[str]:
    """``tool`` (a resolved path) with ``args`` in bwrap, seeing ``read``
    read-only and ``write`` read-write, its environment the profile's and
    ``env``. Read binds come last, so a file read from inside a writable
    directory stays read-only."""
    command = [bwrap, *_SANDBOX_PROFILE, *_system_binds(), *_user_font_binds()]
    for name, value in (env or {}).items():
        command += ["--setenv", name, value]
    if not tool.startswith(tuple(root + "/" for root in _SYSTEM_ROOTS)):
        command += ["--ro-bind", tool, tool]
    for flag, paths in (("--bind", write), ("--ro-bind", read)):
        for path in paths:
            name = os.path.abspath(path)
            command += [flag, os.path.realpath(name), name]
    return [*command, "--", tool, *args]


# The probe's result, guarded by its lock so concurrent first callers probe once.
_SANDBOX_LOCK = threading.Lock()
_sandbox: tuple[str | None, str] | None = None


def sandbox_state() -> tuple[str | None, str]:
    """``(bwrap, "bwrap")`` when Poppler tools can run confined, else
    ``(None, "none (<reason>)")``; probed once per process, by running
    ``pdfinfo -v`` the way every tool runs."""
    global _sandbox
    with _SANDBOX_LOCK:
        if _sandbox is None:
            _sandbox = _probe_sandbox()
        return _sandbox


def _probe_sandbox() -> tuple[str | None, str]:
    if os.environ.get("FLATPAK_ID"):
        reason = "flatpak"
    elif (bwrap := shutil.which("bwrap")) is None:
        reason = "bwrap not installed"
    elif (pdfinfo := shutil.which("pdfinfo")) is None:
        reason = "no pdfinfo to probe with"
    else:
        probe = _sandboxed(bwrap, os.path.realpath(pdfinfo), ["-v"], (), ())
        try:
            result = subprocess.run(probe, capture_output=True, text=True, check=False, timeout=10)  # noqa: TID251  # probes bwrap itself
        except (OSError, subprocess.SubprocessError) as error:
            reason = f"bwrap failed: {error}"
        else:
            if result.returncode == 0:
                return bwrap, "bwrap"
            reason = f"bwrap failed: {result.stderr.strip()[:200]}"
    logger.warning(f"PDF tools in this process run without a sandbox: {reason}")
    return None, f"none ({reason})"


def confined(
    argv: list[str],
    *,
    read: Iterable[str | os.PathLike[str]] = (),
    write: Iterable[str | os.PathLike[str]] = (),
    env: Mapping[str, str] | None = None,
) -> list[str]:
    """``argv`` of a Poppler tool, run in a bwrap sandbox that sees only the
    files in ``read`` (read-only) and the directories in ``write``, with
    ``env`` added to its cleared environment.

    Paths are bound at their absolute names, which the tool must be given;
    ``argv[0]`` is resolved here, so the sandbox needs no PATH. Without a
    usable bwrap the command runs as given, in the caller's environment. A
    tool that fails inside the sandbox has failed: callers never retry it
    unconfined.
    """
    bwrap, _state = sandbox_state()
    if bwrap is None:
        return argv
    tool = shutil.which(argv[0])
    if tool is None:
        return argv
    return _sandboxed(bwrap, os.path.realpath(tool), argv[1:], read, write, env)


def run_confined(
    argv: list[str],
    *,
    read: Iterable[str | os.PathLike[str]] = (),
    write: Iterable[str | os.PathLike[str]] = (),
    timeout: float,
    check: bool = False,
    text: bool = True,
    env: Mapping[str, str] | None = None,
) -> subprocess.CompletedProcess:
    """Run a Poppler tool in its sandbox (``confined``) and capture its output.

    Text output is decoded as UTF-8, Poppler's output encoding, with
    undecodable bytes replaced, so a malformed document cannot raise here.
    """
    encoding = "utf-8" if text else None
    errors = "replace" if text else None
    try:
        completed = subprocess.run(  # noqa: TID251  # the owner of Poppler subprocesses
            confined(argv, read=read, write=write),
            capture_output=True,
            timeout=timeout,
            check=False,
            encoding=encoding,
            errors=errors,
            env=env,
        )
    except subprocess.TimeoutExpired as error:
        raise subprocess.TimeoutExpired(
            os.path.basename(argv[0]), error.timeout, error.output, error.stderr
        ) from error
    if check and completed.returncode:
        raise PdfToolError(completed.returncode, argv, completed.stdout, completed.stderr)
    return completed


class PdfToolError(subprocess.CalledProcessError):
    """A Poppler tool's failure, told by the tool's name, its exit status and
    the last line of its error output rather than the sandbox command line."""

    def __str__(self) -> str:
        stderr = self.stderr
        if isinstance(stderr, bytes):
            stderr = stderr.decode("utf-8", "replace")
        cause = next(
            (line.strip() for line in reversed((stderr or "").splitlines()) if line.strip()), ""
        )
        status = f"{os.path.basename(self.cmd[0])} failed with exit status {self.returncode}"
        return f"{status}: {cause}" if cause else status


def is_regular_file(path: str | os.PathLike[str]) -> bool:
    """Whether ``path`` is a regular file itself, not a link to one: what a
    confined tool wrote is read only then, so a tool that plants a link
    cannot hand the app another file of the user's."""
    try:
        return stat.S_ISREG(os.lstat(path).st_mode)
    except OSError:
        return False


def get_pdf_page_count(file_path: str, use_cache: bool = True) -> int:
    """Get the number of pages in a PDF file using pdfinfo.

    Args:
        file_path: Path to the PDF file
        use_cache: Whether to use cached values (default: True)

    Returns:
        Number of pages, or 0 if unable to determine
    """
    if not file_path or not os.path.exists(file_path):
        return 0

    if not use_cache:
        return _get_page_count_uncached(file_path)
    try:
        info = os.stat(file_path)
    except OSError:
        return 0
    return _get_page_count_cached(file_path, info.st_mtime_ns, info.st_size)


@lru_cache(maxsize=256)
def _get_page_count_cached(file_path: str, _mtime_ns: int, _size: int) -> int:
    return _get_page_count_uncached(file_path)


def _get_page_count_uncached(file_path: str) -> int:
    """Get page count without caching.

    Args:
        file_path: Path to the PDF file

    Returns:
        Number of pages, or 0 if unable to determine
    """
    try:
        source = os.path.abspath(file_path)
        result = run_confined(["pdfinfo", source], read=[source], timeout=10, check=False)

        for line in result.stdout.split("\n"):
            if line.startswith("Pages:"):
                return int(line.split(":")[1].strip())

    except subprocess.TimeoutExpired:
        logger.warning(f"Timeout getting page count for {os.path.basename(file_path)}")
    except ValueError as e:
        logger.warning(f"Invalid page count value in {os.path.basename(file_path)}: {e}")
    except (OSError, subprocess.SubprocessError):
        logger.exception(f"Error getting page count for {os.path.basename(file_path)}")

    return 0


def get_pdf_thumbnail(file_path: str, max_size: int = 200) -> bytes | None:
    """Get a thumbnail of the first page of a PDF.

    Args:
        file_path: Path to the PDF file
        max_size: Maximum width/height in pixels (default: 200)

    Returns:
        PNG image bytes or None if extraction failed
    """
    if not file_path or not os.path.exists(file_path):
        return None

    return render_pdf_page_to_png(file_path, page_num=0, size=max_size)


def get_pdf_info(file_path: str) -> dict[str, Any]:
    """Get metadata about a PDF file.

    Args:
        file_path: Path to the PDF file

    Returns:
        Dictionary with PDF info (pages, title, author, file_size, etc.)
    """
    info: dict[str, Any] = {
        "pages": 0,
        "title": "",
        "author": "",
        "file_size": 0,
        "file_size_mb": 0.0,
    }

    if not file_path or not os.path.exists(file_path):
        return info

    try:
        size = os.path.getsize(file_path)
        info["file_size"] = size
        info["file_size_mb"] = round(size / (1024 * 1024), 2)
    except OSError:
        pass

    # Get page count and metadata from one pdfinfo snapshot.
    try:
        source = os.path.abspath(file_path)
        result = run_confined(["pdfinfo", source], read=[source], timeout=10, check=False)

        for line in result.stdout.split("\n"):
            if ":" in line:
                key, value = line.split(":", 1)
                key = key.strip().lower()
                value = value.strip()

                if key == "pages":
                    try:
                        info["pages"] = int(value)
                    except ValueError:
                        logger.debug("Invalid PDF page count: %s", value)
                elif key == "title" and value:
                    info["title"] = value
                elif key == "author" and value:
                    info["author"] = value

    except (OSError, subprocess.SubprocessError) as e:
        logger.debug(f"Could not get PDF metadata: {e}")

    return info


def render_pdf_page_to_png(
    pdf_path: str,
    page_num: int,
    size: int = 200,
) -> bytes | None:
    """PNG bytes of one page (0-indexed), its longer side ``size`` pixels,
    rendered by a confined pdftoppm.

    Returns:
        PNG image bytes, or None if rendering failed
    """
    source = os.path.abspath(pdf_path)
    page = str(page_num + 1)
    command = ["pdftoppm", "-png", "-scale-to", str(size), "-f", page, "-l", page, "-singlefile"]
    try:
        result = run_confined(
            [*command, source], read=[source], timeout=30, check=False, text=False
        )
    except (OSError, subprocess.SubprocessError) as e:
        logger.error(f"Error rendering PDF page: {e}")
        return None
    if result.returncode != 0 or not result.stdout:
        logger.error(f"pdftoppm could not render page {page}: {result.stderr[:200]!r}")
        return None
    return result.stdout


# Pillow decoders allowed on bytes from outside: the formats screenshots,
# pdfimages, pdftoppm and our own outputs come in. Pillow picks a plugin from
# the content, whatever the file is called, and some (EPS, through Ghostscript)
# run external code.
_SAFE_IMAGE_FORMATS = frozenset(
    ("AVIF", "BMP", "GIF", "JPEG", "JPEG2000", "PNG", "PPM", "TIFF", "WEBP")
)


def safe_image_formats() -> tuple[str, ...]:
    """The ``_SAFE_IMAGE_FORMATS`` this Pillow build can decode."""
    from PIL import Image

    Image.init()
    return tuple(name for name in sorted(_SAFE_IMAGE_FORMATS) if name in Image.OPEN)


def open_image(source: Any) -> "Image.Image":
    """``PIL.Image.open`` limited to ``_SAFE_IMAGE_FORMATS``: any other format
    raises ``UnidentifiedImageError``."""
    from PIL import Image

    return Image.open(source, formats=safe_image_formats())


def image_page_count(image: "Image.Image") -> int:
    """The pages an opened image makes: one per frame of a TIFF, as fax and
    scanner batches store their pages; one for any other format, whose extra
    frames are animation or a preview."""
    from PIL import TiffImagePlugin

    return image.n_frames if isinstance(image, TiffImagePlugin.TiffImageFile) else 1


def upright_image_page(image: "Image.Image", index: int) -> "Image.Image":
    """Page ``index`` (from 0, see ``image_page_count``) of an opened image,
    turned as its EXIF orientation says: a new image for the caller to close."""
    from PIL import ImageOps

    image.seek(index)
    return ImageOps.exif_transpose(image)


# Gray modes wider than 8 bits, which Pillow's convert() clips to 0..255 instead
# of scaling. Pillow opens a 16-bit PPM as "I", so "I" is read on the 16-bit scale.
_WIDE_GRAY_MODES = frozenset(("I;16", "I;16L", "I;16B", "I;16N", "I", "F"))


def rgb_image(image: "Image.Image") -> "Image.Image":
    """``image`` in 8-bit RGB as a page shows it: wide gray samples scaled to
    8 bits (float samples read as 0..1) and transparency composited on white.
    An image already in RGB without transparency is returned itself; any other
    is a new image for the caller to close."""
    from PIL import Image

    if image.mode in _WIDE_GRAY_MODES:
        import numpy as np

        samples = np.asarray(image)
        if image.mode == "F":
            gray = np.rint(np.clip(samples, 0.0, 1.0) * 255.0).astype(np.uint8)
        else:
            wide = np.clip(samples, 0, 65535).astype(np.uint32)
            gray = ((wide * 255 + 32767) // 65535).astype(np.uint8)
        transparent = image.info.get("transparency")
        if isinstance(transparent, int):
            gray[samples == transparent] = 255
        with Image.fromarray(gray) as gray_image:
            return gray_image.convert("RGB")
    if not image.has_transparency_data:
        return image if image.mode == "RGB" else image.convert("RGB")
    with (
        image.convert("RGBA") as foreground,
        Image.new("RGBA", image.size, (255, 255, 255, 255)) as page,
    ):
        page.alpha_composite(foreground)
        return page.convert("RGB")


def is_jpeg(source: Any) -> bool:
    """Whether a path's file, or a binary stream from where it stands,
    starts with a JPEG start-of-image marker."""
    if hasattr(source, "read"):
        start = source.tell()
        head = source.read(3)
        source.seek(start)
        return head == b"\xff\xd8\xff"
    with open(source, "rb") as f:
        return f.read(3) == b"\xff\xd8\xff"


def open_image_header(source: Any) -> "Image.Image":
    """An image opened for its size, format, EXIF and JPEG tables, never
    decoded. A JPEG skips Pillow's decompression-bomb check, which guards
    decoding, so a phone photo of any size reads; anything else opens as
    ``open_image``."""
    from PIL import JpegImagePlugin

    if is_jpeg(source):
        return JpegImagePlugin.JpegImageFile(source)
    return open_image(source)


# The most pixels a JPEG may store to be decoded at a reduced scale: 200 MP
# phone photos and some margin. A baseline file is decoded one row of blocks
# at a time, so its memory follows the reduced size, but every block is still
# entropy-decoded, so its decode time follows the stored size.
MAX_JPEG_STORED_PIXELS = 256_000_000


def open_jpeg_within(
    source: Any, full_pixels: float, reduced_pixels: float
) -> "tuple[JpegImagePlugin.JpegImageFile, int]":
    """A JPEG opened to decode whole when it holds at most ``full_pixels``,
    else at the largest of libjpeg's 1/2, 1/4 and 1/8 scales that holds at
    most ``reduced_pixels``, and that scale's divisor (1 when whole).

    A file that needs a reduced scale raises ValueError when no scale fits,
    when it stores over ``MAX_JPEG_STORED_PIXELS``, or when it is progressive:
    libjpeg keeps all of a progressive file's coefficients.

    The scale bounds the decode, so Pillow's decompression-bomb check, which
    ``Image.open`` makes on the stored size, is not needed here; this opens
    JPEG only and raises SyntaxError on anything else.
    """
    from PIL import JpegImagePlugin

    image = JpegImagePlugin.JpegImageFile(source)
    width, height = image.size
    if width * height <= full_pixels:
        return image, 1
    if width * height > MAX_JPEG_STORED_PIXELS or image.info.get("progressive"):
        kind = "progressive JPEG" if image.info.get("progressive") else "JPEG"
        image.close()
        raise ValueError(f"{kind} of {width}x{height} is too large to decode reduced")
    for scale in (2, 4, 8):
        # libjpeg rounds a scaled size up; draft() picks the largest scale
        # the requested size allows, so it is asked for the rounded-down one.
        if -(-width // scale) * -(-height // scale) <= reduced_pixels:
            image.draft(None, (max(width // scale, 1), max(height // scale, 1)))
            if image.size[0] * image.size[1] <= reduced_pixels:
                return image, scale
            break
    image.close()
    raise ValueError(
        f"JPEG of {width}x{height} does not decode within "
        f"{reduced_pixels / 1_000_000:g} MP even at 1/8 scale"
    )


def open_page_image(path: str) -> "Image.Image":
    """An image file opened to become PDF pages, as ``open_image`` does, except
    that a JPEG over the OCR image limit, such as a 200 MP phone photo, decodes
    at the largest 1/2, 1/4 or 1/8 scale within it."""
    if not is_jpeg(path):
        return open_image(path)
    from bigocrpdf.services.ocr.config import DEFAULT_MAX_IMAGE_MEGAPIXELS

    max_pixels = DEFAULT_MAX_IMAGE_MEGAPIXELS * 1_000_000
    return open_jpeg_within(path, max_pixels, max_pixels)[0]


# Image extensions recognized as valid inputs.
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp", ".avif")


def is_image_file(file_path: str) -> bool:
    """Check if a file path has a supported image extension.

    Args:
        file_path: Path to check

    Returns:
        True if the file is a supported image type
    """
    return file_path.lower().endswith(IMAGE_EXTENSIONS)


class UnreadableImagesError(ValueError):
    """Images that could not be read, so no PDF was made of them."""

    def __init__(self, paths: list[str]) -> None:
        super().__init__(
            "Could not read image(s): " + ", ".join(os.path.basename(path) for path in paths)
        )
        self.paths = paths


def images_to_pdf(image_paths: list[str], output_path: str | None = None) -> str:
    """Convert one or more images to a single PDF file.

    Every page of every image (see ``image_page_count``) becomes a page,
    upright by its EXIF orientation and in RGB (see ``rgb_image``). Each page
    is written to its own PDF in a temporary folder before the next is
    decoded, and qpdf joins them reading one at a time, so memory follows the
    largest image rather than the sum: pikepdf would hold every page it merges
    in memory.

    Args:
        image_paths: List of image file paths to convert
        output_path: Optional output path. If None, a temp file in /tmp is created.

    Returns:
        Path to the created PDF file

    Raises:
        UnreadableImagesError: Images that could not be read; no PDF is written then.
        ValueError: No image paths.
        RuntimeError: If conversion fails
    """
    import pikepdf
    from PIL import Image

    from bigocrpdf.utils.temp_manager import mkdtemp, remove_dir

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
                with open_page_image(path) as source:
                    for index in range(image_page_count(source)):
                        page_file = os.path.join(page_folder, f"{len(page_files)}.pdf")
                        with upright_image_page(source, index) as image:
                            page = rgb_image(image)
                            try:
                                page.save(page_file, format="PDF")
                            finally:
                                if page is not image:
                                    page.close()
                        page_files.append(page_file)
            except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
                logger.exception(f"Failed to open image {path}")
                unreadable.append(path)

        if unreadable:
            raise UnreadableImagesError(unreadable)

        owns_output = output_path is None
        if owns_output:
            from bigocrpdf.utils.temp_manager import mkstemp

            # A fixed name: an image's own name can be too long for the temporary one.
            fd, output_path = mkstemp(prefix="bigocr_images_", suffix=".pdf")
            os.close(fd)

        try:
            pikepdf.Job(["qpdf", "--empty", "--pages", *page_files, "--", output_path]).run()
        except (OSError, pikepdf.PdfError) as e:
            if owns_output:
                from bigocrpdf.utils.temp_manager import remove_file

                remove_file(output_path)
            raise RuntimeError(f"Failed to create PDF from images: {e}") from e
    finally:
        remove_dir(page_folder)

    logger.info(f"Created PDF from {len(image_paths)} image(s): {output_path}")
    return output_path


# Map the user-facing page-layout setting to a PDF catalog ``/PageLayout``
# name (ISO 32000 §7.7.2). ``"default"`` omits the key so the viewer chooses.
PAGE_LAYOUT_NAMES: dict[str, str] = {
    "single": "/SinglePage",
    "continuous": "/OneColumn",
    "two_page": "/TwoColumnLeft",
}


def set_root_page_layout(pdf: Any, page_layout: str) -> bool:
    """Set the document catalog ``/PageLayout`` from the page-layout setting.

    Controls how viewers (notably mobile readers) arrange pages on open:
    one page at a time, continuous vertical scroll, or two-up. ``"default"``
    (or any unknown value) leaves the catalog untouched so the viewer decides.

    ``pdf`` is a ``pikepdf.Pdf``. Returns True when a name was written.
    """
    import pikepdf

    name = PAGE_LAYOUT_NAMES.get(page_layout)
    if name is None:
        return False
    pdf.Root.PageLayout = pikepdf.Name(name)
    return True
