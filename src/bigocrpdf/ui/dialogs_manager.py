"""Dialogs of the main window."""

import os
from collections.abc import Callable
from typing import TYPE_CHECKING

import gi

gi.require_version("Adw", "1")
from gi.repository import Adw

from bigocrpdf.ui.file_save_controller import FileSaveController
from bigocrpdf.ui.pdf_options_controller import PDFOptionsController
from bigocrpdf.ui.text_viewer_controller import TextViewerController
from bigocrpdf.utils.i18n import _, ngettext
from bigocrpdf.utils.logger import logger
from bigocrpdf.utils.pdf_utils import UnreadableImagesError, images_to_pdf

if TYPE_CHECKING:
    from bigocrpdf.services.settings import OcrSettings


class DialogsManager:
    """Manages all dialogs and modal windows for the application"""

    def __init__(
        self,
        parent,
        settings: "OcrSettings",
        show_toast: Callable[[str], None],
    ) -> None:
        """Initialize the dialogs manager

        Args:
            parent: Parent window for modal dialogs.
        """
        self._parent = parent
        self._settings = settings
        self._show_toast = show_toast
        self._file_save = FileSaveController(parent, show_toast)
        self._text_viewer = TextViewerController(
            parent,
            settings,
            show_toast,
            self._file_save,
        )
        self._pdf_options = PDFOptionsController(parent, settings)

    def show_pdf_options_dialog(self, callback: Callable[[bool], None]) -> None:
        """Present PDF output settings."""
        self._pdf_options.show_pdf_options_dialog(callback)

    def show_extracted_text(self, file_path: str) -> None:
        """Present extracted text for a processed file."""
        self._text_viewer.show_extracted_text(file_path)

    def show_image_merge_dialog(
        self,
        image_files: list[str],
        *,
        heading: str,
        body: str,
        on_complete: Callable[[], None] | None = None,
    ) -> None:
        """Show dialog asking whether to merge images into one PDF or keep separate.

        Args:
            image_files: Paths to the image files.
            heading: Dialog heading text.
            body: Dialog body text.
            on_complete: Optional callback invoked after files are added.
        """
        if not image_files:
            logger.warning("Image merge dialog opened without images")
            if on_complete is not None:
                on_complete()
            return

        dialog = Adw.AlertDialog()
        dialog.set_heading(heading)
        dialog.set_body(body)
        dialog.add_response("separate", _("Separate PDFs"))
        dialog.add_response("merge", _("Merge into One PDF"))
        dialog.set_response_appearance("merge", Adw.ResponseAppearance.SUGGESTED)
        dialog.set_default_response("merge")

        def on_response(_dialog: Adw.AlertDialog, response: str) -> None:
            if response == "merge":
                if self.queue_images_as_pdfs([image_files]):
                    self._show_toast(
                        ngettext(
                            "Merged {count} image into one PDF",
                            "Merged {count} images into one PDF",
                            len(image_files),
                        ).format(count=len(image_files))
                    )
            elif response == "separate":
                self.queue_images_as_pdfs([[image_path] for image_path in image_files])

            if on_complete is not None:
                on_complete()

        dialog.connect("response", on_response)
        dialog.present(self._parent)

    def queue_images_as_pdfs(self, groups: list[list[str]]) -> int:
        """Queue one PDF made of each group of images, named after its first
        image, and return how many were queued. A toast says what failed,
        naming the images that could not be read."""
        queued = 0
        unreadable: list[str] = []
        other_failure = False
        for image_files in groups:
            try:
                pdf_path = images_to_pdf(image_files)
            except UnreadableImagesError as error:
                unreadable.extend(error.paths)
                continue
            except (OSError, RuntimeError, ValueError) as error:
                logger.error("Failed to convert images to PDF: %s", error)
                other_failure = True
                continue
            if self._settings._add_generated_file(pdf_path, image_files[0]):
                queued += 1
            else:
                other_failure = True

        if unreadable:
            self._show_toast(
                ngettext(
                    "Could not read the image {files}",
                    "Could not read the images {files}",
                    len(unreadable),
                ).format(files=", ".join(os.path.basename(path) for path in unreadable))
            )
        elif other_failure:
            self._show_toast(_("Error adding files"))
        return queued
