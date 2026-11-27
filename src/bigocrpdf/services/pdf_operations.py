"""PDF split, merge, compress, delete, extract, rotate, insert, reorder and
info. No GTK dependency: the CLI and the GUI both call it.
"""

import io
import logging
import os
import tempfile
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import pikepdf
from PIL import Image

from bigocrpdf.constants import MIN_IMAGE_DIMENSION_PX
from bigocrpdf.services.ocr.config import DEFAULT_MAX_IMAGE_MEGAPIXELS
from bigocrpdf.services.ocr.ocr_document_io import publish_ocr_pdfs
from bigocrpdf.services.ocr.pdf_image_decoder import PdfImageDecoder
from bigocrpdf.utils.durable_writes import write_file_atomically
from bigocrpdf.utils.i18n import _

logger = logging.getLogger(__name__)

_MAX_COMPRESS_PIXELS = DEFAULT_MAX_IMAGE_MEGAPIXELS * 1_000_000
_JPEG_COLOR_SPACES = {
    "L": pikepdf.Name.DeviceGray,
    "RGB": pikepdf.Name.DeviceRGB,
    "CMYK": pikepdf.Name.DeviceCMYK,
}


def _friendly_error(e: Exception, sources: tuple[str | Path, ...]) -> str:
    """Map common exceptions to user-friendly messages (Nielsen's heuristic #9).

    ``sources`` are the files the operation reads: a permission error on one
    of them is about reading it, any other is about writing the output.
    """
    if isinstance(e, FileNotFoundError):
        return _("Could not find the file. Was it moved or deleted?")
    if isinstance(e, PermissionError):
        if e.filename is not None and os.fspath(e.filename) in {os.fspath(s) for s in sources}:
            return _("You do not have permission to read {name}.").format(
                name=os.path.basename(e.filename)
            )
        return _("Cannot write to this folder. Choose a different location.")
    if isinstance(e, pikepdf.PasswordError):
        return _("This PDF is password-protected. Remove the password first.")
    if isinstance(e, pikepdf.PdfError):
        return _("The PDF file appears to be damaged or invalid: {error}").format(error=e)
    return str(e)


def _fail(e: Exception, *sources: str | Path) -> "OperationResult":
    """Create a failed OperationResult from an exception raised while reading
    ``sources``."""
    return OperationResult(
        success=False,
        message=_friendly_error(e, sources),
    )


@dataclass
class PDFInfo:
    """Basic information about a PDF file."""

    path: str
    page_count: int
    file_size_bytes: int
    title: str = ""
    author: str = ""
    creator: str = ""
    encrypted: bool = False
    pdf_version: str = ""

    @property
    def file_size_mb(self) -> float:
        return self.file_size_bytes / (1024 * 1024)


@dataclass
class SplitResult:
    """Result of a split operation."""

    output_files: list[str] = field(default_factory=list)
    total_pages: int = 0
    parts: int = 0


@dataclass
class OperationResult:
    """Generic result for PDF operations."""

    success: bool
    message: str = ""
    output_path: str = ""
    pages_affected: int = 0


def _refuse_pages_outside(pages: list[int], total: int) -> OperationResult | None:
    """Refuse page numbers the document does not have, naming them."""
    outside = sorted({page for page in pages if not 1 <= page <= total})
    if not outside:
        return None
    return OperationResult(
        success=False,
        message=f"Pages outside the document ({total} pages): {', '.join(map(str, outside))}",
    )


def _save_pdf_atomically(pdf: pikepdf.Pdf, output_path: Path, **save_options) -> None:
    """Save a PDF beside its destination and publish it only when complete."""
    write_file_atomically(output_path, lambda staged: pdf.save(str(staged), **save_options))


def _save_and_close_pdf_atomically(pdf: pikepdf.Pdf, output_path: Path) -> None:
    """Publish a newly built PDF and close it on every exit path."""
    try:
        _save_pdf_atomically(pdf, output_path)
    finally:
        pdf.close()


def get_pdf_info(pdf_path: str | Path) -> PDFInfo:
    """Get basic information about a PDF file.

    Args:
        pdf_path: Path to the PDF file.

    Returns:
        PDFInfo with metadata.

    Raises:
        FileNotFoundError: If the file does not exist.
        pikepdf.PdfError: If the file is not a valid PDF.
    """
    pdf_path = str(pdf_path)
    if not os.path.isfile(pdf_path):
        raise FileNotFoundError(f"File not found: {pdf_path}")

    file_size = os.path.getsize(pdf_path)

    with pikepdf.open(pdf_path) as pdf:
        page_count = len(pdf.pages)
        info = PDFInfo(
            path=pdf_path,
            page_count=page_count,
            file_size_bytes=file_size,
            pdf_version=str(pdf.pdf_version),
            encrypted=pdf.is_encrypted,
        )

        # Read outside a with block: leaving one writes the XMP back over the
        # Info dictionary, which empties it when the document has no XMP.
        meta = pdf.open_metadata()
        docinfo = pdf.docinfo
        info.title = str(meta.get("dc:title") or docinfo.get("/Title", ""))
        author = meta.get("dc:creator")  # a list of names when the XMP is well formed
        if isinstance(author, list):
            author = ", ".join(author)
        info.author = str(author or docinfo.get("/Author", ""))
        info.creator = str(docinfo.get("/Creator") or meta.get("xmp:CreatorTool", ""))

    return info


def pages_named(pdf_path: str | Path, ranges: list[tuple[int, int]]) -> list[int]:
    """The sorted page numbers ``ranges`` (1-indexed, inclusive) name in ``pdf_path``.

    The ranges are checked against the page count before any page is listed,
    so a range past the last page costs nothing to refuse.

    Raises:
        ValueError: naming the ranges outside the document, or why it cannot be read.
    """
    try:
        with pikepdf.open(pdf_path) as pdf:
            total = len(pdf.pages)
    except (OSError, pikepdf.PdfError) as error:
        raise ValueError(_friendly_error(error, (pdf_path,))) from error
    outside = [_range_label(start, end) for start, end in ranges if end > total]
    if outside:
        raise ValueError(f"Pages outside the document ({total} pages): {', '.join(outside)}")
    return sorted({page for start, end in ranges for page in range(start, end + 1)})


def _range_label(start: int, end: int) -> str:
    return str(start) if start == end else f"{start}-{end}"


def _save_split_part(pdf: pikepdf.Pdf, path: Path) -> None:
    """Save and close one staged split part, with only the resources its pages use."""
    try:
        pdf.remove_unreferenced_resources()
        pdf.save(path)
    finally:
        pdf.close()


def split_by_pages(
    pdf_path: str | Path,
    output_dir: str | Path,
    pages_per_file: int,
    *,
    prefix: str = "",
) -> SplitResult:
    """Split a PDF into multiple files with a fixed number of pages each.

    Args:
        pdf_path: Path to the source PDF.
        output_dir: Directory where output files will be created.
        pages_per_file: Maximum number of pages per output file.
        prefix: Optional filename prefix (default: source filename stem).

    Returns:
        SplitResult with list of created files.
    """
    if pages_per_file < 1:
        raise ValueError("pages_per_file must be >= 1")

    def page_groups(src: pikepdf.Pdf) -> list[list[int]]:
        total = len(src.pages)
        return [
            list(range(start, min(start + pages_per_file, total)))
            for start in range(0, total, pages_per_file)
        ]

    return _split_into_parts(Path(pdf_path), Path(output_dir), prefix, page_groups)


def page_groups_within_size(pdf: pikepdf.Pdf, max_bytes: int) -> list[list[int]]:
    """Consecutive page indices grouped so each group's estimated size stays within *max_bytes*.

    Each page is measured saved on its own, so fonts and images that pages share
    count once per page: the estimate runs high, and parts come out smaller than
    the limit rather than larger. A page over the limit by itself is a group alone.
    """
    page_sizes: list[int] = []
    for page in pdf.pages:
        single = pikepdf.Pdf.new()
        single.pages.append(page)
        # Pages may share one resource dictionary that holds every page's images.
        single.remove_unreferenced_resources()
        buffer = io.BytesIO()
        single.save(buffer)
        page_sizes.append(buffer.tell())
        single.close()

    groups: list[list[int]] = []
    current: list[int] = []
    current_size = 0
    for index, size in enumerate(page_sizes):
        if current and current_size + size > max_bytes:
            groups.append(current)
            current, current_size = [], 0
        current.append(index)
        current_size += size
    if current:
        groups.append(current)
    return groups


def split_by_size(
    pdf_path: str | Path,
    output_dir: str | Path,
    max_size_mb: float,
    *,
    prefix: str = "",
) -> SplitResult:
    """Split a PDF so each output file is at most *max_size_mb* megabytes.

    Args:
        pdf_path: Path to the source PDF.
        output_dir: Directory for output files.
        max_size_mb: Maximum file size per part in megabytes.
        prefix: Optional filename prefix.

    Returns:
        SplitResult with created files.
    """
    if max_size_mb <= 0:
        raise ValueError("max_size_mb must be > 0")

    max_bytes = int(max_size_mb * 1024 * 1024)
    return _split_into_parts(
        Path(pdf_path),
        Path(output_dir),
        prefix,
        lambda src: page_groups_within_size(src, max_bytes),
    )


def _split_into_parts(
    pdf_path: Path,
    output_dir: Path,
    prefix: str,
    page_groups: Callable[[pikepdf.Pdf], list[list[int]]],
) -> SplitResult:
    """Publish one numbered PDF per page group, all of them or none."""
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = prefix or pdf_path.stem
    result = SplitResult()

    with tempfile.TemporaryDirectory(prefix=".bigocr_split_", dir=output_dir) as staging:
        staging_dir = Path(staging)
        publications: list[tuple[Path, Path]] = []
        with pikepdf.open(pdf_path) as src:
            result.total_pages = len(src.pages)
            for part_idx, pages in enumerate(page_groups(src), start=1):
                dst = pikepdf.Pdf.new()
                for page_num in pages:
                    dst.pages.append(src.pages[page_num])

                out_name = f"{prefix}_part{part_idx:03d}.pdf"
                staged_path = staging_dir / out_name
                _save_split_part(dst, staged_path)
                publications.append((staged_path, output_dir / out_name))
                logger.info(
                    "Split part %d: pages %d-%d, %.2f MB → %s",
                    part_idx,
                    pages[0] + 1,
                    pages[-1] + 1,
                    staged_path.stat().st_size / (1024 * 1024),
                    out_name,
                )
        published = publish_ocr_pdfs(publications, overwrite=False)
        result.output_files = [str(path) for path in published]
        result.parts = len(published)

    return result


def split_by_ranges(
    pdf_path: str | Path,
    output_dir: str | Path,
    ranges: list[tuple[int, int]],
    *,
    prefix: str = "",
) -> SplitResult:
    """Split a PDF by explicit page ranges.

    Args:
        pdf_path: Path to the source PDF.
        output_dir: Directory for output files.
        ranges: List of (start, end) tuples, 1-indexed inclusive.
        prefix: Optional filename prefix.

    Returns:
        SplitResult with created files.

    Raises:
        ValueError: when no range is given, or a range is outside the document
            or given twice; nothing is written then.
    """
    pdf_path = Path(pdf_path)
    output_dir = Path(output_dir)
    if not prefix:
        prefix = pdf_path.stem

    result = SplitResult()
    with pikepdf.open(pdf_path) as src:
        total = len(src.pages)
        result.total_pages = total
        _refuse_bad_ranges(ranges, total)

        output_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".bigocr_split_", dir=output_dir) as staging:
            staging_dir = Path(staging)
            publications: list[tuple[Path, Path]] = []
            for start, end in ranges:
                dst = pikepdf.Pdf.new()
                for pn in range(start - 1, end):
                    dst.pages.append(src.pages[pn])

                out_name = f"{prefix}_pages{start}-{end}.pdf"
                staged_path = staging_dir / out_name
                _save_split_part(dst, staged_path)
                publications.append((staged_path, output_dir / out_name))
                logger.info("Prepared pages %d-%d → %s", start, end, out_name)
            published = publish_ocr_pdfs(publications, overwrite=False)
    result.output_files = [str(path) for path in published]
    result.parts = len(published)
    return result


def _refuse_bad_ranges(ranges: list[tuple[int, int]], total: int) -> None:
    """Raise ValueError naming every range outside the document or given twice.

    Two equal ranges would stage the same part name, so the second would fail
    after the first was published.
    """
    if not ranges:
        raise ValueError("No page ranges to split")
    labels = [_range_label(start, end) for start, end in ranges]
    outside = [
        label
        for label, (start, end) in zip(labels, ranges, strict=True)
        if not 1 <= start <= end <= total
    ]
    if outside:
        raise ValueError(f"Ranges outside the document ({total} pages): {', '.join(outside)}")
    repeated = sorted({label for label in labels if labels.count(label) > 1})
    if repeated:
        raise ValueError(f"Ranges given more than once: {', '.join(repeated)}")


def merge_pdfs(
    input_paths: list[str | Path],
    output_path: str | Path,
) -> OperationResult:
    """Merge multiple PDF files into one.

    Args:
        input_paths: List of PDF file paths to merge (in order).
        output_path: Path for the merged output PDF.

    Returns:
        OperationResult.
    """
    if not input_paths:
        return OperationResult(success=False, message=_("No input files provided."))

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    dst = pikepdf.Pdf.new()
    total_pages = 0
    open_sources: list[pikepdf.Pdf] = []

    try:
        # An input that cannot be read fails the merge: a document without it
        # would read as complete.
        for input_path in input_paths:
            path = Path(input_path)
            src = pikepdf.open(path)
            open_sources.append(src)
            count = len(src.pages)
            for page in src.pages:
                dst.pages.append(page)
            total_pages += count
            logger.info("Merged %d pages from %s", count, path.name)

        _save_pdf_atomically(dst, output_path)
        logger.info("Merged PDF saved: %s (%d pages)", output_path, total_pages)

        return OperationResult(
            success=True,
            message=f"Merged {len(input_paths)} files → {total_pages} pages",
            output_path=str(output_path),
            pages_affected=total_pages,
        )
    except (OSError, pikepdf.PdfError, ValueError) as e:
        logger.error("Merge failed: %s", e)
        return _fail(e, *input_paths)
    finally:
        for src in open_sources:
            src.close()
        dst.close()


def extract_pages(
    pdf_path: str | Path,
    output_path: str | Path,
    pages: list[int],
) -> OperationResult:
    """Extract specific pages into a new PDF.

    Args:
        pdf_path: Source PDF path.
        output_path: Output PDF path.
        pages: List of 1-indexed page numbers to extract.

    Returns:
        OperationResult.
    """
    pdf_path = Path(pdf_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        with pikepdf.open(pdf_path) as src:
            total = len(src.pages)
            if refusal := _refuse_pages_outside(pages, total):
                return refusal
            if not pages:
                return OperationResult(success=False, message="No pages to extract")

            dst = pikepdf.Pdf.new()
            for p in pages:
                dst.pages.append(src.pages[p - 1])

            _save_and_close_pdf_atomically(dst, output_path)

            logger.info("Extracted pages %s → %s", pages, output_path)
            return OperationResult(
                success=True,
                message=f"Extracted {len(pages)} pages",
                output_path=str(output_path),
                pages_affected=len(pages),
            )
    except (OSError, pikepdf.PdfError, ValueError) as e:
        logger.error("Extract failed: %s", e)
        return _fail(e, pdf_path)


def delete_pages(
    pdf_path: str | Path,
    output_path: str | Path,
    pages: list[int],
) -> OperationResult:
    """Remove specific pages from a PDF.

    Args:
        pdf_path: Source PDF path.
        output_path: Output PDF path.
        pages: List of 1-indexed page numbers to remove.

    Returns:
        OperationResult.
    """
    pdf_path = Path(pdf_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        with pikepdf.open(pdf_path) as src:
            total = len(src.pages)
            if refusal := _refuse_pages_outside(pages, total):
                return refusal
            pages_to_delete = set(pages)

            if not pages_to_delete:
                return OperationResult(success=False, message="No pages to delete")

            if len(pages_to_delete) >= total:
                return OperationResult(
                    success=False,
                    message="Cannot delete all pages from the document",
                )

            dst = pikepdf.Pdf.new()
            kept = 0
            for i in range(total):
                if (i + 1) not in pages_to_delete:
                    dst.pages.append(src.pages[i])
                    kept += 1

            _save_and_close_pdf_atomically(dst, output_path)

            logger.info(
                "Deleted pages %s, kept %d pages → %s",
                sorted(pages_to_delete),
                kept,
                output_path,
            )
            return OperationResult(
                success=True,
                message=f"Deleted {len(pages_to_delete)} pages, {kept} remaining",
                output_path=str(output_path),
                pages_affected=len(pages_to_delete),
            )
    except (OSError, pikepdf.PdfError, ValueError) as e:
        logger.error("Delete pages failed: %s", e)
        return _fail(e, pdf_path)


def insert_pages(
    pdf_path: str | Path,
    insert_path: str | Path,
    output_path: str | Path,
    at_page: int = 0,
    *,
    source_pages: list[int] | None = None,
) -> OperationResult:
    """Insert pages from another PDF into the target document.

    Args:
        pdf_path: Target PDF path.
        insert_path: PDF whose pages will be inserted.
        output_path: Output PDF path.
        at_page: 1-indexed position where pages are inserted (0 = append at end).
        source_pages: Optional list of 1-indexed pages from insert_path to use.
                      If None, all pages are inserted.

    Returns:
        OperationResult.
    """
    pdf_path = Path(pdf_path)
    insert_path = Path(insert_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        with pikepdf.open(pdf_path) as target, pikepdf.open(insert_path) as source:
            target_total = len(target.pages)
            source_total = len(source.pages)

            # Determine which pages to insert
            if source_pages is not None:
                if refusal := _refuse_pages_outside(source_pages, source_total):
                    return refusal
                insert_indices = [p - 1 for p in source_pages]
            else:
                insert_indices = list(range(source_total))

            if not insert_indices:
                return OperationResult(
                    success=False,
                    message="No valid pages to insert",
                )

            if not 0 <= at_page <= target_total + 1:
                return OperationResult(
                    success=False,
                    message=(
                        f"Position {at_page} is outside the document "
                        f"(1 to {target_total + 1}, or 0 to append)"
                    ),
                )
            # 0-indexed; 0 and the position after the last page append.
            insert_pos = at_page - 1 if at_page else target_total

            dst = pikepdf.Pdf.new()

            # Copy pages before insert point
            for i in range(insert_pos):
                dst.pages.append(target.pages[i])

            for idx in insert_indices:
                dst.pages.append(source.pages[idx])

            # Copy pages after insert point
            for i in range(insert_pos, target_total):
                dst.pages.append(target.pages[i])

            _save_and_close_pdf_atomically(dst, output_path)

            logger.info(
                "Inserted %d pages at position %d → %s",
                len(insert_indices),
                insert_pos + 1,
                output_path,
            )
            return OperationResult(
                success=True,
                message=f"Inserted {len(insert_indices)} pages at position {insert_pos + 1}",
                output_path=str(output_path),
                pages_affected=len(insert_indices),
            )
    except (OSError, pikepdf.PdfError, ValueError) as e:
        logger.error("Insert pages failed: %s", e)
        return _fail(e, pdf_path, insert_path)


def rotate_pages(
    pdf_path: str | Path,
    output_path: str | Path,
    pages: list[int],
    angle: int,
) -> OperationResult:
    """Rotate specific pages in a PDF.

    Args:
        pdf_path: Source PDF path.
        output_path: Output PDF path.
        pages: List of 1-indexed page numbers to rotate.
        angle: Rotation angle in degrees (90, 180, 270 / -90).

    Returns:
        OperationResult.
    """
    pdf_path = Path(pdf_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    angle = angle % 360
    if angle not in (0, 90, 180, 270):
        return OperationResult(success=False, message=f"Invalid angle: {angle}")

    if angle == 0:
        return OperationResult(success=True, message="No rotation needed", pages_affected=0)

    try:
        with pikepdf.open(pdf_path) as pdf:
            total = len(pdf.pages)
            if refusal := _refuse_pages_outside(pages, total):
                return refusal
            pages_to_rotate = set(pages)

            if not pages_to_rotate:
                return OperationResult(success=False, message="No pages to rotate")

            for p in pages_to_rotate:
                page = pdf.pages[p - 1]
                current = int(page.get("/Rotate", 0))
                page.Rotate = (current + angle) % 360

            _save_pdf_atomically(pdf, output_path)

            rotated = len(pages_to_rotate)
            logger.info("Rotated %d pages by %d° → %s", rotated, angle, output_path)
            return OperationResult(
                success=True,
                message=f"Rotated {rotated} pages by {angle}°",
                output_path=str(output_path),
                pages_affected=rotated,
            )
    except (OSError, pikepdf.PdfError, ValueError) as e:
        logger.error("Rotate failed: %s", e)
        return _fail(e, pdf_path)


def compress_pdf(
    pdf_path: str | Path,
    output_path: str | Path,
    *,
    image_quality: int = 60,
    image_dpi: int = 150,
) -> OperationResult:
    """Compress a PDF by reducing image quality and applying stream compression.

    Uses PIL to re-encode images at lower quality/resolution, and pikepdf's
    stream compression for all other streams.

    Args:
        pdf_path: Source PDF path.
        output_path: Output PDF path.
        image_quality: JPEG quality for image re-encoding (1-95, default 60).
        image_dpi: Target DPI for images (default 150).

    Returns:
        OperationResult.
    """
    pdf_path = Path(pdf_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    original_size = os.path.getsize(pdf_path)

    try:
        with pikepdf.open(pdf_path) as pdf, PdfImageDecoder() as decoder:
            images_compressed = 0
            seen_objgen: set = set()

            for page in pdf.pages:
                images_compressed += _compress_page_images(
                    pdf,
                    page,
                    decoder,
                    image_quality,
                    image_dpi,
                    seen_objgen,
                )

            # Remove unreferenced objects and enable stream compression
            pdf.remove_unreferenced_resources()
            _save_pdf_atomically(
                pdf,
                output_path,
                compress_streams=True,
                object_stream_mode=pikepdf.ObjectStreamMode.generate,
            )

        new_size = os.path.getsize(str(output_path))
        ratio = (1 - new_size / original_size) * 100 if original_size > 0 else 0

        logger.info(
            "Compressed: %.2f MB → %.2f MB (%.1f%% reduction, %d images re-encoded)",
            original_size / 1048576,
            new_size / 1048576,
            ratio,
            images_compressed,
        )
        return OperationResult(
            success=True,
            message=(
                f"Compressed {original_size / 1048576:.2f} MB → "
                f"{new_size / 1048576:.2f} MB ({ratio:.1f}% reduction)"
            ),
            output_path=str(output_path),
            pages_affected=images_compressed,
        )
    except (OSError, pikepdf.PikepdfError, ValueError) as e:
        logger.error("Compress failed: %s", e)
        return _fail(e, pdf_path)


def _compress_page_images(
    pdf: pikepdf.Pdf,
    page: pikepdf.Page,
    decoder: PdfImageDecoder,
    quality: int,
    target_dpi: int,
    seen_objgen: set | None = None,
) -> int:
    """Compress images in a single page.

    Args:
        seen_objgen: Set of (objgen) tuples already processed. Shared across pages
                     to avoid re-processing the same XObject stream reference.

    Returns:
        Number of images compressed.
    """
    if seen_objgen is None:
        seen_objgen = set()

    count = 0

    try:
        resources = page.get("/Resources", {})
        xobjects = resources.get("/XObject", {})
    except (AttributeError, TypeError):
        return 0

    for key in list(xobjects.keys()):
        try:
            obj = xobjects[key]
            if not _should_compress_xobject(obj, seen_objgen):
                continue
            if _compress_xobject_image(pdf, page, decoder, xobjects, key, obj, quality, target_dpi):
                count += 1

        # TypeError is a /Width or /Height that is not an integer.
        except (pikepdf.PikepdfError, OSError, TypeError, ValueError) as e:
            logger.debug("Skipping image %s: %s", key, e)
            continue

    return count


def _should_compress_xobject(obj, seen_objgen: set) -> bool:
    if not isinstance(obj, pikepdf.Stream):
        return False
    if obj.get("/Subtype") != pikepdf.Name.Image:
        return False
    if obj.objgen in seen_objgen:
        return False
    seen_objgen.add(obj.objgen)
    # A JPEG cannot carry a mask or a /Decode array, nor a stencil mask's meaning,
    # and a bilevel JBIG2 or CCITT image decodes to no mode a JPEG holds.
    if obj.get("/Filter") in (pikepdf.Name.JBIG2Decode, pikepdf.Name.CCITTFaxDecode):
        return False
    return not any(name in obj for name in ("/SMask", "/Mask", "/Decode", "/ImageMask"))


def _compress_xobject_image(
    pdf: pikepdf.Pdf,
    page: pikepdf.Page,
    decoder: PdfImageDecoder,
    xobjects,
    key,
    obj,
    quality: int,
    target_dpi: int,
) -> bool:
    width = int(obj.get("/Width", 0))
    height = int(obj.get("/Height", 0))
    if width < MIN_IMAGE_DIMENSION_PX or height < MIN_IMAGE_DIMENSION_PX:
        return False
    pil_img = decoder.open(obj, _MAX_COMPRESS_PIXELS)
    if pil_img is None or pil_img.mode not in _JPEG_COLOR_SPACES:
        return False

    original_size = _xobject_raw_size(obj, width, height)
    pil_img = _downsample_image_for_dpi(pil_img, width, height, page, target_dpi)
    jpeg_data = _encode_pdf_image_as_jpeg(pil_img, quality)
    if len(jpeg_data) >= original_size * 0.90:
        return False

    xobjects[key] = _new_jpeg_xobject(pdf, jpeg_data, pil_img)
    return True


def _xobject_raw_size(obj, width: int, height: int) -> int:
    try:
        return len(obj.read_raw_bytes())
    except (pikepdf.PdfError, OSError):
        return width * height * 3


def _downsample_image_for_dpi(
    pil_img: Image.Image, width: int, height: int, page: pikepdf.Page, target_dpi: int
) -> Image.Image:
    current_dpi = _page_image_dpi(page, width, height)
    if current_dpi <= target_dpi * 1.2:
        return pil_img
    scale = target_dpi / current_dpi
    new_w = max(MIN_IMAGE_DIMENSION_PX, int(width * scale))
    new_h = max(MIN_IMAGE_DIMENSION_PX, int(height * scale))
    return pil_img.resize((new_w, new_h), Image.Resampling.LANCZOS)


def _page_image_dpi(page: pikepdf.Page, width: int, height: int) -> float:
    try:
        mbox = page.MediaBox
        page_width_pt = float(mbox[2]) - float(mbox[0])
        page_height_pt = float(mbox[3]) - float(mbox[1])
        if page_width_pt > 0 and page_height_pt > 0:
            return max(width / (page_width_pt / 72), height / (page_height_pt / 72))
    except (AttributeError, TypeError, ValueError, ZeroDivisionError):
        pass
    return 300


def _encode_pdf_image_as_jpeg(pil_img: Image.Image, quality: int) -> bytes:
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=quality, optimize=True)
    return buf.getvalue()


def _new_jpeg_xobject(pdf: pikepdf.Pdf, jpeg_data: bytes, pil_img: Image.Image) -> pikepdf.Stream:
    new_img = pikepdf.Stream(pdf, jpeg_data)
    new_img["/Type"] = pikepdf.Name.XObject
    new_img["/Subtype"] = pikepdf.Name.Image
    new_img["/Width"] = pil_img.width
    new_img["/Height"] = pil_img.height
    new_img["/ColorSpace"] = _JPEG_COLOR_SPACES[pil_img.mode]
    if pil_img.mode == "CMYK":
        # PIL writes CMYK JPEGs inverted, as Adobe applications do.
        new_img["/Decode"] = pikepdf.Array([1, 0] * 4)
    new_img["/BitsPerComponent"] = 8
    new_img["/Filter"] = pikepdf.Name.DCTDecode
    return new_img


def reorder_pages(
    pdf_path: str | Path,
    output_path: str | Path,
    new_order: list[int],
) -> OperationResult:
    """Reorder pages in a PDF.

    Args:
        pdf_path: Source PDF path.
        output_path: Output PDF path.
        new_order: Every 1-indexed page number once, in the desired order.

    Returns:
        OperationResult.
    """
    pdf_path = Path(pdf_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        with pikepdf.open(pdf_path) as src:
            total = len(src.pages)
            if refusal := _refuse_pages_outside(new_order, total):
                return refusal
            if sorted(new_order) != list(range(1, total + 1)):
                missing = sorted(set(range(1, total + 1)) - set(new_order))
                repeated = sorted(p for p, count in Counter(new_order).items() if count > 1)
                problems = []
                if missing:
                    problems.append(f"missing {', '.join(map(str, missing))}")
                if repeated:
                    problems.append(f"repeated {', '.join(map(str, repeated))}")
                return OperationResult(
                    success=False,
                    message=(
                        f"The order must list each of the {total} pages once: {'; '.join(problems)}"
                    ),
                )

            dst = pikepdf.Pdf.new()
            for p in new_order:
                dst.pages.append(src.pages[p - 1])

            _save_and_close_pdf_atomically(dst, output_path)

            logger.info("Reordered %d pages → %s", total, output_path)
            return OperationResult(
                success=True,
                message=f"Reordered {total} pages",
                output_path=str(output_path),
                pages_affected=total,
            )
    except (OSError, pikepdf.PdfError, ValueError) as e:
        logger.error("Reorder failed: %s", e)
        return _fail(e, pdf_path)


def reverse_pages(
    pdf_path: str | Path,
    output_path: str | Path,
) -> OperationResult:
    """Reverse the page order of a PDF.

    Args:
        pdf_path: Source PDF path.
        output_path: Output PDF path.

    Returns:
        OperationResult.
    """
    try:
        with pikepdf.open(pdf_path) as src:
            total = len(src.pages)
            order = list(range(total, 0, -1))
        return reorder_pages(pdf_path, output_path, order)
    except (OSError, pikepdf.PdfError, ValueError) as e:
        logger.error("Reverse failed: %s", e)
        return _fail(e, pdf_path)
