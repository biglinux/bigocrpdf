"""The confined process ``pdf_image_decoder`` keeps to decode PDF images.

Each request on stdin is a JSON line (``kind``, ``max_pixels``,
``reduced_pixels``, ``length``) and ``length`` bytes: a PDF whose /Root /Image
is an image XObject (kind ``image``), or a JPEG or JPEG 2000 stream as a PDF
stores it (kind ``jpeg`` or ``jpx``). A process forked from this one, its
modules already imported, decodes each, its address space limited to what the
image declares and its CPU time to the decode timeout. The answer on stdout is
an 8-byte big-endian length, a JSON header of that length (``mode``, ``size``,
``palette``, or ``refused`` with the reason), and the raw pixels; a fork that
dies before answering has its refusal written here.
"""

import json
import os
import resource
import subprocess
import sys
from io import BytesIO
from typing import cast

import pikepdf
from pikepdf.jbig2 import JBIG2DecoderInterface, set_decoder
from PIL import Image, Jpeg2KImagePlugin

from bigocrpdf.constants import PDF_IMAGE_DECODE_TIMEOUT_SECS
from bigocrpdf.utils.pdf_utils import open_jpeg_within

# What a PDF reader decodes under each filter: nothing else, whatever another
# format's decoder would make of the bytes.
_SIGNATURES = {
    "/DCTDecode": (b"\xff\xd8\xff",),
    "/JPXDecode": (b"\x00\x00\x00\x0cjP  \r\n\x87\n", b"\xff\x4f\xff\x51"),
}
# Room for the interpreter's own allocations and the decoders' tables.
_SLACK_BYTES = 64 << 20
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


def stores_its_format(filter_name: str, data: bytes) -> bool:
    """Whether ``data`` starts as the format ``/DCTDecode`` or ``/JPXDecode`` names."""
    return data.startswith(_SIGNATURES[filter_name])


def _decode_bytes(pixels: int, components: int, bits: int) -> int:
    """The most a decode of ``pixels`` holds at once: their samples of ``bits``
    four times (the stream's decoded copy, its copy in Python, the /Decode
    remap, a decoder's working planes) and Pillow's image and its raw copy, a
    byte per pixel for one component of up to 8 bits and four otherwise."""
    samples = -(-pixels * components * bits // 8)
    pillow = 1 if components == 1 and bits <= 8 else 4
    return 4 * samples + 2 * pillow * pixels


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


def _limit_memory(decode_bytes: int, payload: bytes) -> None:
    """Hold this process to its size now, the request's copies and ``decode_bytes``."""
    with open("/proc/self/statm", encoding="ascii") as statm:
        address_space = int(statm.read().split()[0]) * os.sysconf("SC_PAGE_SIZE")
    limit = address_space + _SLACK_BYTES + 3 * len(payload) + decode_bytes
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))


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


def _under_last_filter(pdf: pikepdf.Pdf, xobject: pikepdf.Stream, filters: list) -> bytes:
    """The stream's bytes with every filter but its last undone."""
    if len(filters) == 1:
        return xobject.read_raw_bytes()
    outer = pdf.make_stream(xobject.read_raw_bytes(), Filter=pikepdf.Array(filters[:-1]))
    parameters = xobject.get("/DecodeParms")
    if isinstance(parameters, pikepdf.Array):
        outer.DecodeParms = pikepdf.Array(list(parameters)[:-1])
    return outer.read_bytes()


def _decode_image(payload: bytes, max_pixels: int) -> Image.Image:
    with pikepdf.open(BytesIO(payload)) as pdf:
        xobject = cast(pikepdf.Stream, pdf.Root.Image)
        width, height = int(xobject.Width), int(xobject.Height)
        bits = int(xobject.get("/BitsPerComponent", 8))
        if not 1 <= bits <= 16:
            raise ValueError(f"{bits} bits per component")
        _limit_memory(_decode_bytes(width * height, _declared_components(xobject), bits), payload)
        filters = xobject.get("/Filter")
        filters = list(filters) if isinstance(filters, pikepdf.Array) else [filters]
        if str(filters[-1]) in _SIGNATURES:
            stored = _under_last_filter(pdf, xobject, filters)
            if not stores_its_format(str(filters[-1]), stored):
                raise ValueError(f"the {filters[-1]} stream holds another format")
        pikepdf.PdfImage.MAX_IMAGE_PIXELS = max_pixels
        image = pikepdf.PdfImage(xobject).as_pil_image(apply_mask=False)
        image.load()
    if image.width * image.height > max_pixels:
        raise ValueError(f"the image decodes to {image.width}x{image.height} pixels")
    return image


def _decode_stored(kind: str, payload: bytes, max_pixels: int, reduced_pixels: int) -> Image.Image:
    """A JPEG within ``max_pixels``, or decoded at the largest 1/2, 1/4 or 1/8
    scale within ``reduced_pixels``; a JPEG 2000 image within ``max_pixels``."""
    if kind == "jpeg":
        image, _scale = open_jpeg_within(BytesIO(payload), max_pixels, reduced_pixels)
    else:
        image = Jpeg2KImagePlugin.Jpeg2KImageFile(BytesIO(payload))
        if image.width * image.height > max_pixels:
            raise ValueError(f"the image holds {image.width}x{image.height} pixels")
    # Counted as 16-bit samples: a progressive JPEG keeps a 16-bit coefficient
    # per sample, and JPEG 2000 decodes into 32-bit planes.
    _limit_memory(_decode_bytes(image.width * image.height, len(image.getbands()), 16), payload)
    image.load()
    return image


def _answer(request: dict, payload: bytes) -> int:
    """Decode one request and write its answer: 0 for an image, 1 for a refusal."""
    timeout = PDF_IMAGE_DECODE_TIMEOUT_SECS
    resource.setrlimit(resource.RLIMIT_CPU, (timeout, timeout + 1))
    try:
        if request["kind"] == "image":
            image = _decode_image(payload, request["max_pixels"])
        else:
            image = _decode_stored(
                request["kind"], payload, request["max_pixels"], request["reduced_pixels"]
            )
        header = {
            "mode": image.mode,
            "size": image.size,
            "palette": image.getpalette() if image.mode == "P" else None,
        }
        pixels = image.tobytes()
    except Exception as error:  # noqa: BLE001  # every failure on the image's bytes is its refusal
        _write_answer({"refused": f"{type(error).__name__}: {error}"[:500]})
        return 1
    _write_answer(header, pixels)
    return 0


def _write_answer(header: dict, pixels: bytes = b"") -> None:
    encoded = json.dumps(header).encode()
    for part in (len(encoded).to_bytes(8, "big") + encoded, pixels):
        view = memoryview(part)
        while view:
            view = view[os.write(sys.stdout.fileno(), view) :]


def main() -> None:
    set_decoder(ConfinedJBIG2Decoder(sys.argv[1]))
    requests = sys.stdin.buffer
    while header := requests.readline():
        request = json.loads(header)
        payload = requests.read(request["length"])
        if len(payload) < request["length"]:
            return
        pid = os.fork()
        if pid == 0:
            status = 2
            try:
                status = _answer(request, payload)
            finally:
                os._exit(status)
        status = os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])
        if status not in (0, 1):
            _write_answer({"refused": f"the decoder ended with status {status}"})


if __name__ == "__main__":
    main()
