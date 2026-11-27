"""Decode the images a user's PDF stores, outside the application process.

A few kilobytes of Flate or JPEG can decode to gigabytes whatever /Width and
/Height say, and the decoders are C code reading hostile bytes. So every
image, its XObject copied into a PDF of its own, and every JPEG or JPEG 2000
stream pdfimages writes, goes to the confined decoding process
(``utils/decoding_child``), which forks one decoder per image, limited in
memory and CPU time. The pixels come back raw; nothing here decodes them.
"""

import threading
from io import BytesIO
from typing import Any, Self

import pikepdf
from PIL import Image

from bigocrpdf.utils.decoding_child import stores_its_format
from bigocrpdf.utils.decoding_process import MODE_BITS, DecodingProcess
from bigocrpdf.utils.logger import logger

# What the child keeps of the image dictionary: its masks are never decoded.
_IMAGE_KEYS = frozenset(
    {
        "/Type",
        "/Subtype",
        "/Width",
        "/Height",
        "/BitsPerComponent",
        "/ColorSpace",
        "/Decode",
        "/DecodeParms",
        "/Filter",
        "/ImageMask",
        "/Length",
    }
)


class PdfImageDecoder:
    """Decodes the images of a user's PDF for one job, in forks of the job's
    decoding process, started at its first image and ended by ``close``. One
    thread uses it at a time; a set ``cancel_event`` ends a decode in
    progress with InterruptedError."""

    def __init__(self, cancel_event: threading.Event | None = None) -> None:
        self._process = DecodingProcess(cancel_event)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        """End the decoding process, and with it any decode it runs."""
        self._process.close()

    def open(self, xobject: pikepdf.Stream, max_pixels: float) -> Image.Image | None:
        """The image XObject's own samples as PIL, without its masks, or None
        when it is larger than ``max_pixels`` or cannot be decoded within the
        decoders' memory and time limits. Never raises for the image's content."""
        self._process.raise_if_cancelled()
        try:
            width, height = int(xobject.get("/Width", 0)), int(xobject.get("/Height", 0))
        except (TypeError, ValueError):
            logger.info("Skipping an image whose size is not a number")
            return None
        if width <= 0 or height <= 0 or width * height > max_pixels:
            logger.info(f"Skipping a {width}x{height} image: past {max_pixels:.0f} pixels")
            return None
        try:
            payload = _standalone_pdf(xobject)
        except (pikepdf.PikepdfError, OSError, ValueError) as error:
            logger.info(f"Skipping an image that cannot be copied: {error}")
            return None
        return self._decode({"kind": "image", "max_pixels": int(max_pixels)}, payload)

    def open_stored(
        self, data: bytes, filter_name: str, max_pixels: float, reduced_pixels: float = 0
    ) -> Image.Image | None:
        """A JPEG (``/DCTDecode``) or JPEG 2000 (``/JPXDecode``) stream as a
        PDF stores it and ``pdfimages -j -jp2`` writes it, read as stored,
        whatever its Exif orientation says: within ``max_pixels``, or a JPEG
        past it at the largest 1/2, 1/4 or 1/8 scale within ``reduced_pixels``.
        None when it cannot be decoded so."""
        self._process.raise_if_cancelled()
        if not stores_its_format(filter_name, data):
            logger.info(f"Skipping an image whose {filter_name} stream holds another format")
            return None
        fields = {
            "kind": "jpeg" if filter_name == "/DCTDecode" else "jpx",
            "max_pixels": int(max_pixels),
            "reduced_pixels": int(reduced_pixels),
        }
        return self._decode(fields, data)

    def _decode(self, fields: dict[str, Any], payload: bytes) -> Image.Image | None:
        try:
            [frame] = self._process.frames(fields, payload, MODE_BITS)
        except ValueError as error:  # a refusal, or an answer of other than one image
            logger.info(f"Skipping an image the decoder refused: {error}")
            return None
        return frame.image()


def _standalone_pdf(xobject: pikepdf.Stream) -> bytes:
    """A PDF whose /Root /Image is the image, its streams copied raw."""
    with pikepdf.new() as scratch:
        image = scratch.copy_foreign(xobject)
        for key in set(image.keys()) - _IMAGE_KEYS:
            del image[key]
        scratch.Root.Image = image
        buffer = BytesIO()
        scratch.save(
            buffer, stream_decode_level=pikepdf.StreamDecodeLevel.none, compress_streams=False
        )
        return buffer.getvalue()
