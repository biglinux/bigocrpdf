"""PDF page rotation: reading /Rotate, applying editor rotations, rotating
images for OCR, and mapping OCR coordinates back to PDF space.
"""

import logging
import math
from dataclasses import dataclass
from pathlib import Path

import pikepdf

from bigocrpdf.utils.pdf_utils import open_pdf

logger = logging.getLogger(__name__)


@dataclass
class PageRotation:
    """Unified rotation state for a single PDF page.

    Attributes:
        page_number: 1-indexed page number
        original_pdf_rotation: /Rotate value from original PDF (0, 90, 180, 270)
        editor_rotation: Rotation applied in editor (0, 90, 180, 270)
        deleted: Whether page is marked for deletion
        mediabox: PDF MediaBox as [x0, y0, x1, y1] or None
        user_unit: PDF /UserUnit scale applied to MediaBox coordinates
        image_turn: (mirrored, degrees) the page's drawing matrix applies to
            the stored pixels of its main image, before /Rotate
    """

    page_number: int
    original_pdf_rotation: int = 0
    editor_rotation: int = 0
    deleted: bool = False
    included_for_ocr: bool = True
    mediabox: list[float] | None = None
    user_unit: float = 1.0
    image_turn: tuple[bool, int] = (False, 0)

    @property
    def effective_rotation(self) -> int:
        """Combined rotation = original + editor (mod 360).

        This is the final rotation that should be applied to the PDF page.
        """
        return (self.original_pdf_rotation + self.editor_rotation) % 360


def page_user_unit(page: pikepdf.Page) -> float:
    """The size of the page's unit in points, its /UserUnit; ValueError when
    that is not a positive number."""
    user_unit = float(page.get("/UserUnit", 1))
    if not math.isfinite(user_unit) or user_unit <= 0:
        raise ValueError(f"PDF page has an invalid UserUnit: {user_unit}")
    return user_unit


def inherited_rotation(page: pikepdf.Page) -> int:
    """The page's /Rotate, its own or its nearest ancestor's; 0 when none is
    set or the value is no number, as PDF readers show it.

    The walk up /Parent stops at a node it has seen, since a page tree whose
    /Parent chain loops would otherwise never end.
    """
    node = page.obj
    seen: set[tuple[int, int]] = set()
    while isinstance(node, pikepdf.Dictionary):
        if "/Rotate" in node:
            try:
                return int(node["/Rotate"])
            except (TypeError, ValueError):
                return 0
        # A direct object cannot close a loop: only indirect ones are recorded.
        if node.is_indirect:
            if node.objgen in seen:
                return 0
            seen.add(node.objgen)
        node = node.get("/Parent")
    return 0


def extract_page_rotations(pdf_path: Path) -> list[PageRotation]:
    """Extract rotation info from all pages in a PDF.

    Resolves both direct and inherited /Rotate values by walking
    the page tree upward when needed.

    Args:
        pdf_path: Path to the PDF file

    Returns:
        List of PageRotation for each page (index = page_number - 1)
    """
    rotations = []

    with open_pdf(pdf_path) as pdf:
        for page_num, page in enumerate(pdf.pages, 1):
            rotation = inherited_rotation(page) % 360
            if rotation not in (0, 90, 180, 270):
                rotation = round(rotation / 90) * 90 % 360

            # Get MediaBox (use property for inheritance)
            mediabox = None
            if hasattr(page, "mediabox") and page.mediabox:
                mediabox = [float(x) for x in page.mediabox]
            user_unit = page_user_unit(page)

            rotations.append(
                PageRotation(
                    page_number=page_num,
                    original_pdf_rotation=rotation,
                    mediabox=mediabox,
                    user_unit=user_unit,
                )
            )

    return rotations


def apply_editor_modifications(
    rotations: list[PageRotation],
    page_modifications: list[dict] | None,
) -> list[PageRotation]:
    """Apply editor modifications to rotation list.

    Args:
        rotations: Base rotation info from PDF
        page_modifications: List of modifications from editor UI, e.g.:
            [{"page_number": 2, "rotation": 90, "deleted": False}, ...]

    Returns:
        Updated list of PageRotation with editor changes applied
    """
    if not page_modifications:
        return rotations

    mod_lookup = {m["page_number"]: m for m in page_modifications}

    for rot in rotations:
        if rot.page_number in mod_lookup:
            mod = mod_lookup[rot.page_number]
            rot.editor_rotation = mod.get("rotation", 0)
            rot.deleted = mod.get("deleted", False)
            rot.included_for_ocr = mod.get("included_for_ocr", True)

    return rotations


def apply_final_rotation_to_pdf(
    pdf_path: Path,
    rotations: list[PageRotation],
    start_page: int = 1,
) -> None:
    """Apply final rotation and deletions to PDF file, in place.

    Args:
        pdf_path: Path to PDF to modify
        rotations: List of PageRotation with editor modifications
        start_page: Starting page number for index mapping (for page range processing)
    """
    with open_pdf(pdf_path, allow_overwriting_input=True) as pdf:
        apply_editor_changes(pdf, rotations, start_page)
        pdf.save(pdf_path)

    logger.info(f"Applied modifications to: {pdf_path}")


def apply_editor_changes(
    pdf: pikepdf.Pdf,
    rotations: list[PageRotation],
    start_page: int = 1,
) -> None:
    """Add each page's editor rotation to its /Rotate, its own or inherited,
    and remove the pages deleted or excluded from OCR.

    Args:
        pdf: Open PDF whose page at index ``i`` is page ``start_page + i``
        rotations: List of PageRotation with editor modifications
        start_page: Starting page number for index mapping (for page range processing)
    """
    by_page = {r.page_number: r for r in rotations}
    pages_to_delete = []
    for i, page in enumerate(pdf.pages):
        page_num = start_page + i
        rot_info = by_page.get(page_num)
        if rot_info is None:
            continue

        if rot_info.editor_rotation % 360:
            page.rotate(rot_info.editor_rotation, relative=True)
            logger.info(f"Page {page_num}: rotated by {rot_info.editor_rotation}°")

        if rot_info.deleted or not rot_info.included_for_ocr:
            pages_to_delete.append(i)
            reason = "deleted" if rot_info.deleted else "excluded from OCR"
            logger.info(f"Page {page_num}: marked for removal ({reason})")

    for idx in reversed(pages_to_delete):
        del pdf.pages[idx]
