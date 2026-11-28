"""The PDF image model, decoded in the confined decoding process
(``utils/decoding_child``): an image XObject's samples with its color space,
/Decode and filters, CCITT and JBIG2 among them, never its masks."""

import os
import subprocess
from io import BytesIO
from typing import cast

import pikepdf
from pikepdf.jbig2 import JBIG2DecoderInterface, set_decoder
from PIL import Image

from bigocrpdf.utils.decoding_child import limit_memory, stores_its_format

_COMPONENTS = {
    "/DeviceGray": 1,
    "/CalGray": 1,
    "/Indexed": 1,
    "/Separation": 1,
    "/DeviceRGB": 3,
    "/CalRGB": 3,
    "/Lab": 3,
    "/DeviceCMYK": 4,
}


def _decode_bytes(pixels: int, components: int, bits: int) -> int:
    """The most a decode of ``pixels`` holds at once: their samples of ``bits``
    four times (the stream's decoded copy, its copy in Python, the /Decode
    remap, a decoder's working planes) and Pillow's image and its raw copy, a
    byte per pixel for one component of up to 8 bits and four otherwise."""
    samples = -(-pixels * components * bits // 8)
    pillow = 1 if components == 1 and bits <= 8 else 4
    return 4 * samples + 2 * pillow * pixels


# pikepdf decodes CCITT through libtiff, which needed 4 bytes a pixel beside
# three times the payload for an A4 page scanned at 600 dpi as a 50% dither,
# the most runs a fax page holds; one more leaves a margin.
_CCITT_DECODE_BYTES_PER_PIXEL = 5


def _declared_components(xobject: pikepdf.Stream) -> int:
    """The samples per pixel the image's color space declares, one to four:
    no decoder here keeps more, and an unknown space counts four."""
    if xobject.get("/ImageMask", False):
        return 1
    space = xobject.get("/ColorSpace")
    family = space[0] if isinstance(space, pikepdf.Array) and len(space) else space
    count = _COMPONENTS.get(str(family), 4)
    if isinstance(space, pikepdf.Array) and len(space) > 1:
        if family == "/ICCBased" and isinstance(space[1], pikepdf.Stream):
            count = space[1].get("/N", 4)
        elif family == "/DeviceN" and isinstance(space[1], pikepdf.Array):
            count = len(space[1])
    return min(max(count, 1), 4) if isinstance(count, int) else 4


def jpeg_decode_map(xobject: pikepdf.Stream) -> list[float] | None:
    """The /Decode a gray or RGB JPEG image is drawn through, when it is not
    the default.

    pikepdf and pdfimages leave /Decode on a JPEG to the codec, which knows
    none, while Poppler draws through it. A CMYK JPEG's /Decode undoes the
    Adobe inversion Pillow already undoes, and a JPEG 2000 ignores /Decode
    (ISO 32000-2, 8.9.5).
    """
    filters = xobject.get("/Filter")
    last = filters[-1] if isinstance(filters, pikepdf.Array) and len(filters) else filters
    decode = xobject.get("/Decode")
    if last != pikepdf.Name.DCTDecode or not isinstance(decode, pikepdf.Array):
        return None
    components = _declared_components(xobject)
    try:
        values = [float(value) for value in decode]
    except (TypeError, ValueError):
        return None
    if components not in (1, 3) or len(values) != 2 * components:
        return None
    return None if values == [0.0, 1.0] * components else values


def _through_decode(image: Image.Image, decode: list[float]) -> Image.Image:
    """``image``'s 8-bit samples mapped through ``decode``, as Poppler draws them."""
    if len(decode) != 2 * len(image.getbands()):
        raise ValueError(f"a {image.mode} JPEG drawn through a /Decode of {len(decode)} values")
    table: list[int] = []
    for low, high in zip(decode[::2], decode[1::2], strict=True):
        table.extend(
            round(min(1.0, max(0.0, low + sample / 255 * (high - low))) * 255)
            for sample in range(256)
        )
    return image.point(table)


def _memory_file(data: bytes) -> int:
    fd = os.memfd_create("jbig2", os.MFD_CLOEXEC)
    os.write(fd, data)
    return fd


class ConfinedJBIG2Decoder(JBIG2DecoderInterface):
    """pikepdf's JBIG2 decoder: jbig2dec within this process's confinement and
    limits, reading memory files and writing its PNG to a pipe, so nothing it
    handles outlives it."""

    def __init__(self, program: str) -> None:
        self._program = program

    def check_available(self) -> None:
        if not self._program:
            raise pikepdf.DependencyError("jbig2dec is not installed")

    def decode_jbig2(self, jbig2: bytes, jbig2_globals: bytes) -> bytes:
        inputs = [_memory_file(data) for data in (jbig2_globals, jbig2) if data]
        try:
            completed = subprocess.run(  # noqa: TID251  # already inside the decoder's sandbox
                [
                    self._program,
                    "--embedded",
                    "--format",
                    "png",
                    "--output",
                    "-",
                    *(f"/proc/self/fd/{fd}" for fd in inputs),
                ],
                pass_fds=inputs,
                capture_output=True,
                check=False,
            )
        finally:
            for fd in inputs:
                os.close(fd)
        if completed.returncode:
            cause = completed.stderr.decode("utf-8", "replace").strip().splitlines()
            status = f"jbig2dec failed with exit status {completed.returncode}"
            raise pikepdf.DataDecodingError(f"{status}: {cause[-1]}" if cause else status)
        with Image.open(BytesIO(completed.stdout), formats=["PNG"]) as decoded:
            return decoded.tobytes()


def use_jbig2dec(program: str) -> None:
    """Decode JBIG2 with ``program`` (empty: none installed), confined as this process is."""
    set_decoder(ConfinedJBIG2Decoder(program))


def _under_last_filter(pdf: pikepdf.Pdf, xobject: pikepdf.Stream, filters: list) -> bytes:
    """The stream's bytes with every filter but its last undone."""
    if len(filters) == 1:
        return xobject.read_raw_bytes()
    outer = pdf.make_stream(xobject.read_raw_bytes(), Filter=pikepdf.Array(filters[:-1]))
    parameters = xobject.get("/DecodeParms")
    if isinstance(parameters, pikepdf.Array):
        outer.DecodeParms = pikepdf.Array(list(parameters)[:-1])
    return outer.read_bytes()


def decode_image(payload: bytes, max_pixels: int) -> Image.Image:
    """The samples of the image XObject that is the /Root /Image of the PDF
    ``payload``, within ``max_pixels``, this process's memory limited to
    what it declares."""
    with pikepdf.open(BytesIO(payload)) as pdf:  # noqa: TID251  # bytes the parent sent, no file name
        xobject = cast(pikepdf.Stream, pdf.Root.Image)
        width, height = int(xobject.Width), int(xobject.Height)
        bits = int(xobject.get("/BitsPerComponent", 8))
        if not 1 <= bits <= 16:
            raise ValueError(f"{bits} bits per component")
        components = _declared_components(xobject)
        filters = xobject.get("/Filter")
        filters = list(filters) if isinstance(filters, pikepdf.Array) else [filters]
        budget = _decode_bytes(width * height, components, bits)
        if filters[-1] == pikepdf.Name.CCITTFaxDecode:
            budget = max(budget, _CCITT_DECODE_BYTES_PER_PIXEL * width * height)
        limit_memory(budget + 3 * len(payload))
        if str(filters[-1]) in ("/DCTDecode", "/JPXDecode"):
            stored = _under_last_filter(pdf, xobject, filters)
            if not stores_its_format(str(filters[-1]), stored):
                raise ValueError(f"the {filters[-1]} stream holds another format")
        pikepdf.PdfImage.MAX_IMAGE_PIXELS = max_pixels
        image = pikepdf.PdfImage(xobject).as_pil_image(apply_mask=False)
        image.load()
        if decode := jpeg_decode_map(xobject):
            image = _through_decode(image, decode)
    if image.width * image.height > max_pixels:
        raise ValueError(f"the image decodes to {image.width}x{image.height} pixels")
    return image
