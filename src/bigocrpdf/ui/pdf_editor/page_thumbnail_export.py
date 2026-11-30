"""Page export actions for PDF page thumbnails."""

import glob
import os
import subprocess
import threading
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import gi

gi.require_version("Gtk", "4.0")
from gi.repository import Gio, GLib, Gtk

from bigocrpdf.utils.i18n import _, describe_error, display_text
from bigocrpdf.utils.logger import logger
from bigocrpdf.utils.pdf_utils import is_image_file, is_regular_file, open_pdf, run_confined

if TYPE_CHECKING:
    from bigocrpdf.ui.pdf_editor.editor_window import PDFEditorWindow
    from bigocrpdf.ui.pdf_editor.page_model import PageState
    from bigocrpdf.ui.pdf_editor.page_thumbnail import PageThumbnail

_PAGE_IMAGE_DPI = 300


def _page_tool_outputs(
    tool_args: list[str], source: str, page_num: int, prefix: str, tmpdir: str
) -> list[str]:
    """Run a Poppler tool over one page of *source*, writing under *prefix* in
    *tmpdir*, and list the regular files it wrote."""
    run_confined(
        [*tool_args, "-f", str(page_num), "-l", str(page_num), source, prefix],
        read=[source],
        write=[tmpdir],
        timeout=30,
        check=True,
        text=False,
    )
    return sorted(path for path in glob.glob(f"{prefix}-*") if is_regular_file(path))


class PageThumbnailExporter:
    _COMMON_IMAGE_EXTS = frozenset({".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"})

    def __init__(self, thumbnail: "PageThumbnail") -> None:
        self._thumbnail = thumbnail

    def _save_page_as_image(self) -> None:
        """Save the current page as an image.

        Single-image pages: extracts original if common format, else renders.
        Multi-content pages: renders the full page at 300 DPI, or less when the
        page would exceed the OCR render megapixel budget.
        """
        from bigocrpdf.utils.temp_manager import mkdtemp

        state = self._thumbnail.page_state
        source = state.source_file or self._thumbnail.pdf_path
        page_num = state.page_number
        tmpdir = mkdtemp(prefix="bigocrpdf_save_")
        edited = _edited_page(state, source)

        def on_ready(image: tuple[str | None, str]) -> None:
            extracted, ext = image
            if not extracted:
                self._remove_temp_image_dir(tmpdir)
                self._report_error(_("Could not render page {page}").format(page=page_num))
                return
            base = display_text(os.path.splitext(os.path.basename(source))[0])
            self._open_save_image_dialog(f"{base}_page{page_num}{ext}", extracted, tmpdir)

        def image() -> tuple[str | None, str]:
            if edited is None:
                return self._extract_or_render_page_image(source, page_num, tmpdir)
            return self._render_edited_page(edited, source, tmpdir), ".png"

        run_in_worker(image, on_ready)

    def _render_edited_page(self, page: "PageState", source: str, tmpdir: str) -> str | None:
        """Draw a page turned or flipped as the editor shows it: written as the
        editor saves it, then rendered; an image page at its own pixel size."""
        pdf_path = os.path.join(tmpdir, "page.pdf")
        if _write_edited_page(page, source, pdf_path) is not None:
            return None
        dpi = 72 if is_image_file(source) else _PAGE_IMAGE_DPI
        return self._render_page_image(pdf_path, 1, tmpdir, dpi)

    def _extract_or_render_page_image(
        self,
        source: str,
        page_num: int,
        tmpdir: str,
    ) -> tuple[str | None, str]:
        if is_image_file(source):
            return self._image_file_page(source, page_num, tmpdir)
        if self._count_page_images(source, page_num) == 1 and _shows_stored_image(source, page_num):
            extracted, ext = self._extract_single_page_image(source, page_num, tmpdir)
            if extracted:
                return extracted, ext
        return self._render_page_image(source, page_num, tmpdir), ".png"

    @staticmethod
    def _image_file_page(source: str, page_num: int, tmpdir: str) -> tuple[str | None, str]:
        """The image file itself when it makes one page, else its page
        ``page_num`` written as PNG in ``tmpdir``."""
        from bigocrpdf.utils.image_pages import MAX_PAGE_PIXELS, ImageFile, UnreadableImageError

        path = os.path.join(tmpdir, f"page-{page_num}.png")
        try:
            with ImageFile(source) as image:
                if image.page_count() == 1:
                    return source, os.path.splitext(source)[1].lower()
                with image.page(page_num - 1, MAX_PAGE_PIXELS) as page:
                    page.save(path)
        except (OSError, UnreadableImageError) as error:
            logger.error(f"Could not read page {page_num} of {source}: {error}")
            return None, ".png"
        return path, ".png"

    @staticmethod
    def _count_page_images(source: str, page_num: int) -> int:

        try:
            source = os.path.abspath(source)
            result = run_confined(
                ["pdfimages", "-list", "-f", str(page_num), "-l", str(page_num), source],
                read=[source],
                timeout=10,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return 0
        return sum(1 for line in result.stdout.splitlines()[2:] if line.split())

    def _extract_single_page_image(
        self,
        source: str,
        page_num: int,
        tmpdir: str,
    ) -> tuple[str | None, str]:
        prefix = os.path.join(os.path.abspath(tmpdir), "img")
        source = os.path.abspath(source)
        try:
            files = _page_tool_outputs(["pdfimages", "-all"], source, page_num, prefix, tmpdir)
        except (OSError, subprocess.SubprocessError):
            logger.exception("pdfimages failed")
            return None, ".png"

        if not files:
            return None, ".png"

        ext = os.path.splitext(files[0])[1].lower()
        if ext not in self._COMMON_IMAGE_EXTS:
            return None, ".png"
        return files[0], ext

    @staticmethod
    def _render_page_image(
        source: str, page_num: int, tmpdir: str, dpi: int = _PAGE_IMAGE_DPI
    ) -> str | None:
        import subprocess

        from bigocrpdf.services.ocr.config import DEFAULT_MAX_RENDER_MEGAPIXELS
        from bigocrpdf.services.ocr.resource_manager import (
            select_pdf_page_render_dpi,
        )

        prefix = os.path.join(os.path.abspath(tmpdir), "page")
        source = os.path.abspath(source)
        try:
            dpi = select_pdf_page_render_dpi(source, page_num, dpi, DEFAULT_MAX_RENDER_MEGAPIXELS)
            files = _page_tool_outputs(
                ["pdftoppm", "-png", "-r", str(dpi)], source, page_num, prefix, tmpdir
            )
        except (OSError, ValueError, subprocess.SubprocessError) as e:
            logger.error(f"pdftoppm failed: {e}")
            return None

        return files[0] if files else None

    def _open_save_image_dialog(self, default_name: str, extracted: str, tmpdir: str) -> None:
        file_dialog = Gtk.FileDialog()
        file_dialog.set_initial_name(default_name)
        window = cast("Gtk.Window | None", self._thumbnail.get_root())

        def _on_save(_dialog, result):
            save_path = self._chosen_local_path(_dialog, result)
            if save_path is None:
                self._remove_temp_image_dir(tmpdir)
                return

            def publish() -> str | None:
                from bigocrpdf.utils.durable_writes import copy_file_atomically

                try:
                    copy_file_atomically(extracted, save_path, overwrite=True)
                except (OSError, ValueError) as error:
                    logger.error(f"Could not save page image {save_path}: {error}")
                    return describe_error(error)
                finally:
                    self._remove_temp_image_dir(tmpdir)
                return None

            self._write_in_worker(publish, lambda error: self._report_saved(save_path, error))

        file_dialog.save(window, None, _on_save)

    def _chosen_local_path(self, dialog: Gtk.FileDialog, result: Gio.AsyncResult) -> str | None:
        """Return the picked destination, or None after a cancel or a reported error."""
        try:
            gfile = dialog.save_finish(result)
        except GLib.Error as error:
            if not error.matches(Gtk.dialog_error_quark(), Gtk.DialogError.DISMISSED):
                logger.error(f"Could not choose a destination: {error.message}")
                self._report_error(error.message)
            return None
        path = gfile.get_path() if gfile is not None else None
        if gfile is not None and path is None:
            self._report_error(_("Choose a folder on this computer to save the page."))
        return path

    def _report_saved(self, save_path: str, error: str | None) -> None:
        name = display_text(os.path.basename(save_path))
        if error is not None:
            self._report_error(_("Could not save {name}: {error}").format(name=name, error=error))
            return
        logger.info(f"Saved page export: {save_path}")
        window = self._editor_window()
        if window is not None:
            window._show_info(_("Saved: {}").format(name))

    def _write_in_worker(
        self, work: Callable[[], str | None], done: Callable[[str | None], None]
    ) -> None:
        """Write the page in a worker the editor counts, so quitting waits for it."""
        window = self._editor_window()
        if window is None:
            run_in_worker(work, done)
        else:
            window._run_file_write(work, done)

    def _report_error(self, message: str) -> None:
        window = self._editor_window()
        if window is not None:
            window._show_error(message)

    def _editor_window(self) -> "PDFEditorWindow | None":
        # Imported here: editor_window imports this module through the page grid.
        from bigocrpdf.ui.pdf_editor.editor_window import PDFEditorWindow

        root = self._thumbnail.get_root()
        return root if isinstance(root, PDFEditorWindow) else None

    @staticmethod
    def _remove_temp_image_dir(tmpdir: str) -> None:
        from bigocrpdf.utils.temp_manager import remove_dir

        remove_dir(tmpdir)

    def _save_page_as_pdf(self) -> None:
        """Save the current page as a single-page PDF, turned and flipped as
        the editor shows it."""
        state = self._thumbnail.page_state
        source = state.source_file or self._thumbnail.pdf_path
        page_num = state.page_number
        edited = _edited_page(state, source)
        base = display_text(os.path.splitext(os.path.basename(source))[0])
        default_name = f"{base}_page{page_num}.pdf"

        file_dialog = Gtk.FileDialog()
        file_dialog.set_initial_name(default_name)
        window = cast("Gtk.Window | None", self._thumbnail.get_root())

        def _on_save(_dialog, result):
            save_path = self._chosen_local_path(_dialog, result)
            if save_path is None:
                return
            self._write_in_worker(
                lambda: self._extract_page_pdf(source, page_num, save_path, edited),
                lambda error: self._report_saved(save_path, error),
            )

        file_dialog.save(window, None, _on_save)

    @staticmethod
    def _extract_page_pdf(
        source: str, page_num: int, save_path: str, edited: "PageState | None"
    ) -> str | None:
        """Write one page into a new PDF; return the failure message, if any.

        A PDF page the editor leaves as stored is copied as it is."""
        if edited is None and not is_image_file(source):
            from bigocrpdf.services.pdf_operations import extract_pages

            result = extract_pages(source, save_path, [page_num])
            if result.success:
                return None
            logger.error("Failed to extract page as PDF: %s", result.message)
            return result.message

        from bigocrpdf.ui.pdf_editor.page_model import PageState

        page = edited or PageState(page_number=page_num, position=0, source_file=source)
        return _write_edited_page(page, source, save_path)


def _edited_page(state: "PageState", source: str) -> "PageState | None":
    """A one-page copy of ``state`` when the editor shows the page turned or
    flipped, else None."""
    from bigocrpdf.ui.pdf_editor.page_model import PageState

    if not (state.rotation or state.flip_horizontal or state.flip_vertical):
        return None
    return PageState(
        page_number=state.page_number,
        rotation=state.rotation,
        flip_horizontal=state.flip_horizontal,
        flip_vertical=state.flip_vertical,
        position=0,
        source_file=source,
    )


def _write_edited_page(page: "PageState", source: str, save_path: str) -> str | None:
    """Publish ``page`` as a one-page PDF the way the editor saves it; return
    the failure message, if any."""
    import pikepdf

    from bigocrpdf.ui.pdf_editor.page_model import PDFDocument
    from bigocrpdf.ui.pdf_editor.page_operations import publish_changes_to_pdf

    try:
        publish_changes_to_pdf(PDFDocument(path=source, pages=[page]), save_path)
    except (pikepdf.PikepdfError, OSError, ValueError, IndexError, RuntimeError) as error:
        logger.error("Failed to save the page as PDF: %s", error)
        return describe_error(error)
    return None


def _shows_stored_image(source: str, page_num: int) -> bool:
    """Whether page ``page_num`` (1-based) shows its image as stored: no
    /Rotate, and a drawing that neither turns nor mirrors it. A page that
    cannot be read this way is not taken for one."""
    import pikepdf

    from bigocrpdf.services.ocr.pdf_image_analysis import page_image_positions
    from bigocrpdf.services.ocr.rotation import inherited_rotation

    try:
        with open_pdf(source) as pdf:
            page = pdf.pages[page_num - 1]
            if inherited_rotation(page) % 360:
                return False
            positions = page_image_positions(page, page_num)
    except (pikepdf.PdfError, OSError, IndexError) as error:
        logger.warning(f"Could not read how page {page_num} draws its image: {error}")
        return False
    return [position.turn for position in positions] == [(False, 0)]


def run_in_worker[T](work: Callable[[], T], on_done: Callable[[T], None]) -> None:
    """Run blocking work off the GTK main loop and deliver its result on it."""

    def run() -> None:
        value = work()

        def deliver() -> bool:
            on_done(value)
            return False

        GLib.idle_add(deliver)

    threading.Thread(target=run, daemon=True).start()
