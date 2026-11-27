"""The child process ``pdf_image_decoder`` starts to decode one PDF image.

It reads a PDF whose /Root /Image is the image XObject from stdin, limits its
own address space to its size plus the budget in ``argv[1]`` bytes, and writes
a JSON header line (mode, size, palette) followed by the raw pixels to stdout.
An image past ``argv[2]`` pixels, or one it cannot decode, ends it with a
nonzero status and the reason on stderr.
"""

import json
import os
import resource
import shutil
import sys
from io import BytesIO
from tempfile import TemporaryDirectory
from typing import cast

import pikepdf
from pikepdf.jbig2 import JBIG2DecoderInterface, set_decoder
from PIL import Image

from bigocrpdf.constants import PDF_IMAGE_DECODE_TIMEOUT_SECS
from bigocrpdf.utils.pdf_utils import PdfToolError, is_regular_file, run_confined


class ConfinedJBIG2Decoder(JBIG2DecoderInterface):
    """pikepdf's JBIG2 decoder with jbig2dec run in the Poppler tools' sandbox."""

    def check_available(self) -> None:
        if shutil.which("jbig2dec") is None:
            raise pikepdf.DependencyError("jbig2dec is not installed")

    def decode_jbig2(self, jbig2: bytes, jbig2_globals: bytes) -> bytes:
        with TemporaryDirectory(prefix="bigocrpdf-jbig2-") as scratch:
            image = os.path.join(scratch, "image")
            output = os.path.join(scratch, "image.png")
            with open(image, "wb") as handle:
                handle.write(jbig2)
            inputs = [image]
            if jbig2_globals:
                inputs.insert(0, os.path.join(scratch, "globals"))
                with open(inputs[0], "wb") as handle:
                    handle.write(jbig2_globals)
            argv = ["jbig2dec", "--embedded", "--format", "png", "--output", output, *inputs]
            try:
                run_confined(
                    argv,
                    read=inputs,
                    write=[scratch],
                    timeout=PDF_IMAGE_DECODE_TIMEOUT_SECS,
                    check=True,
                )
            except PdfToolError as error:
                raise pikepdf.DataDecodingError(str(error)) from error
            if not is_regular_file(output):
                raise pikepdf.DataDecodingError("jbig2dec wrote no image")
            with Image.open(output, formats=["PNG"]) as decoded:
                return decoded.tobytes()


def main() -> None:
    budget, max_pixels = int(sys.argv[1]), int(sys.argv[2])
    with open("/proc/self/statm", encoding="ascii") as statm:
        address_space = int(statm.read().split()[0]) * os.sysconf("SC_PAGE_SIZE")
    limit = address_space + budget
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))

    set_decoder(ConfinedJBIG2Decoder())
    pikepdf.PdfImage.MAX_IMAGE_PIXELS = max_pixels
    with pikepdf.open(BytesIO(sys.stdin.buffer.read())) as pdf:
        image = pikepdf.PdfImage(cast(pikepdf.Stream, pdf.Root.Image)).as_pil_image(
            apply_mask=False
        )
    if image.width * image.height > max_pixels:
        sys.exit(f"the image decodes to {image.width}x{image.height} pixels")
    header = {
        "mode": image.mode,
        "size": image.size,
        "palette": image.getpalette() if image.mode == "P" else None,
    }
    sys.stdout.buffer.write(json.dumps(header).encode() + b"\n")
    sys.stdout.buffer.write(image.tobytes())


if __name__ == "__main__":
    main()
