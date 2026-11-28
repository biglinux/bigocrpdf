"""Dialogs of the main window."""

import os
import threading
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import gi

gi.require_version("Adw", "1")
from gi.repository import Adw, GLib

from bigocrpdf.ui.pdf_options_controller import PDFOptionsController
from bigocrpdf.ui.text_viewer_controller import TextViewerController
from bigocrpdf.utils.i18n import _, ngettext
from bigocrpdf.utils.logger import logger
from bigocrpdf.utils.pdf_utils import is_image_file
from bigocrpdf.utils.temp_manager import remove_file

if TYPE_CHECKING:
    from bigocrpdf.services.settings import OcrSettings

# How the files reached the window, which the merge question names.
QueueOrigin = Literal["selected", "pasted", "dropped"]


def _merge_question(origin: QueueOrigin, count: int) -> tuple[str, str]:
    """The heading and body asking how ``count`` images should be queued."""
    if origin == "pasted":
        return _("Multiple Images Pasted"), ngettext(
            "You pasted {count} image. How would you like to add it?",
            "You pasted {count} images. How would you like to add them?",
            count,
        ).format(count=count)
    if origin == "dropped":
        return _("Multiple Images Dropped"), ngettext(
            "You dropped {count} image. How would you like to add it?",
            "You dropped {count} images. How would you like to add them?",
            count,
        ).format(count=count)
    return _("Multiple Images Selected"), ngettext(
        "You selected {count} image. How would you like to add it?",
        "You selected {count} images. How would you like to add them?",
        count,
    ).format(count=count)


@dataclass(frozen=True)
class _Conversion:
    """Groups of images to make one PDF each, and who hears of the result."""

    groups: list[list[str]]
    on_done: Callable[[int], None] | None
    remove_sources: bool


class DialogsManager:
    """Manages all dialogs and modal windows for the application"""

    def __init__(
        self,
        parent,
        settings: "OcrSettings",
        show_toast: Callable[[str], None],
        *,
        is_queue_page: Callable[[], bool],
        show_converting: Callable[[bool], None],
    ) -> None:
        """Initialize the dialogs manager

        Args:
            parent: Parent window for modal dialogs.
            is_queue_page: Whether the window shows the queue, where converted images land.
            show_converting: Shows, or ends showing, that images are being converted.
        """
        self._parent = parent
        self._settings = settings
        self._show_toast = show_toast
        self._is_queue_page = is_queue_page
        self._show_converting = show_converting
        self._text_viewer = TextViewerController(parent, settings)
        self._pdf_options = PDFOptionsController(parent, settings)
        # Main loop only: the real paths of images on their way to the queue,
        # which count as queued, and the conversions not delivered yet.
        self._pending_images: set[str] = set()
        self._undelivered = 0
        self._closed = False
        # Set once the window closes: the conversion in progress stops.
        self._cancel_conversions = threading.Event()
        # One worker converts in the order asked; it ends when none is left.
        self._conversions: deque[_Conversion] = deque()
        self._conversions_lock = threading.Lock()
        self._worker: threading.Thread | None = None

    @property
    def is_converting(self) -> bool:
        """Whether images asked for are still being turned into PDFs."""
        return self._undelivered > 0

    def close(self) -> None:
        """Stop queueing: the conversion in progress stops, those not started
        are skipped, and the PDFs of those finishing are removed instead of queued."""
        self._closed = True
        self._cancel_conversions.set()

    def show_pdf_options_dialog(self, callback: Callable[[bool], None]) -> None:
        """Present PDF output settings."""
        self._pdf_options.show_pdf_options_dialog(callback)

    def show_extracted_text(self, file_path: str) -> None:
        """Present extracted text for a processed file."""
        self._text_viewer.show_extracted_text(file_path)

    def queue_files(
        self,
        file_paths: list[str],
        origin: QueueOrigin,
        on_done: Callable[[int], None],
        on_nothing_new: Callable[[], None] | None = None,
    ) -> bool:
        """Queue the PDFs and images among ``file_paths`` that the queue does
        not hold yet; several images are merged or kept apart as the person
        chooses. ``on_done`` gets how many files joined the queue: the PDFs
        at once, the images once converted.

        False when nothing is left to queue: a toast names the files already
        queued, or those given while the window does not show the queue, and
        ``on_nothing_new`` reports any other case.
        """
        if not self._is_queue_page():
            self._show_not_queued(file_paths)
            return False
        new_files, already_queued = self._split_queued_files(file_paths)
        if already_queued:
            self._show_toast(_already_queued_message(already_queued))
        if not new_files:
            if not already_queued and on_nothing_new is not None:
                on_nothing_new()
            return False

        image_files = [path for path in new_files if is_image_file(path)]
        pdf_files = [path for path in new_files if not is_image_file(path)]
        added = self._settings.add_files(pdf_files) if pdf_files else 0
        if added < len(pdf_files):
            self._show_toast(_("Error adding files"))

        if added or not image_files:
            on_done(added)
        self._pending_images.update(os.path.realpath(path) for path in image_files)
        if len(image_files) > 1:
            self._ask_to_merge(image_files, origin, on_done)
        elif image_files:
            self.queue_images_as_pdfs([image_files], on_done)
        return True

    def _split_queued_files(self, file_paths: list[str]) -> tuple[list[str], list[str]]:
        """The supported regular files the queue does not hold yet, and those it
        holds already, as a queued PDF, as an image one was made from, or as
        an image still on its way."""
        settings = self._settings
        queued_identities = {
            os.path.realpath(path)
            for path in (
                *settings.selected_files,
                *settings.original_file_paths.values(),
                *(
                    source
                    for queued in settings.selected_files
                    for source in settings.generated_sources.get(queued, ())
                ),
            )
        } | self._pending_images
        new_files: list[str] = []
        already_queued: list[str] = []
        for file_path in file_paths:
            if not (file_path.lower().endswith(".pdf") or is_image_file(file_path)):
                logger.warning("Ignoring unsupported file: %s", file_path)
            elif not os.path.isfile(file_path):
                logger.warning("Ignoring missing or non-regular file: %s", file_path)
            elif (identity := os.path.realpath(file_path)) in queued_identities:
                logger.info("Ignoring file already in the queue: %s", file_path)
                already_queued.append(file_path)
            else:
                new_files.append(file_path)
                queued_identities.add(identity)
        return new_files, already_queued

    def _ask_to_merge(
        self, image_files: list[str], origin: QueueOrigin, on_done: Callable[[int], None]
    ) -> None:
        """Ask whether the images become one PDF or one each, then queue them
        and pass how many PDFs were queued to ``on_done``."""
        heading, body = _merge_question(origin, len(image_files))
        dialog = Adw.AlertDialog()
        dialog.set_heading(heading)
        dialog.set_body(body)
        dialog.add_response("separate", _("Separate PDFs"))
        dialog.add_response("merge", _("Merge into One PDF"))
        dialog.set_response_appearance("merge", Adw.ResponseAppearance.SUGGESTED)
        dialog.set_default_response("merge")

        def on_response(_dialog: Adw.AlertDialog, response: str) -> None:
            # The caller's count of queued files is the one notice; the person
            # chose the merge.
            if response == "merge":
                self.queue_images_as_pdfs([image_files], on_done)
            elif response == "separate":
                self.queue_images_as_pdfs([[image_path] for image_path in image_files], on_done)
            else:
                self._pending_images.difference_update(map(os.path.realpath, image_files))
                on_done(0)

        dialog.connect("response", on_response)
        dialog.present(self._parent)

    def queue_images_as_pdfs(
        self,
        groups: list[list[str]],
        on_done: Callable[[int], None] | None = None,
        *,
        remove_sources: bool = False,
    ) -> None:
        """Make one PDF of each group of images, named after its first image,
        on the conversion worker, after the conversions asked before; the
        window shows that images are converting meanwhile. The PDFs join the
        queue, and ``on_done`` gets how many did, only while the window is open
        on the queue: otherwise they are removed. ``remove_sources`` removes
        the images once read, as for a pasted image the caller wrote. A toast
        says what failed, naming the images that could not be read."""
        self._pending_images.update(os.path.realpath(path) for group in groups for path in group)
        self._undelivered += 1
        self._show_converting(True)
        with self._conversions_lock:
            self._conversions.append(_Conversion(groups, on_done, remove_sources))
            worker = None
            if self._worker is None:
                worker = self._worker = threading.Thread(
                    target=self._convert, name="images-to-pdf", daemon=True
                )
        if worker is not None:
            worker.start()

    def _convert(self) -> None:
        """The conversion worker: each conversion in turn, until none is left."""
        from bigocrpdf.utils.image_pages import UnreadableImagesError, images_to_pdf

        while True:
            with self._conversions_lock:
                if not self._conversions:
                    self._worker = None
                    return
                conversion = self._conversions.popleft()
            converted: list[tuple[str, list[str]]] = []
            unreadable: list[str] = []
            other_failure = False
            for image_files in conversion.groups:
                if self._closed:
                    break
                try:
                    pdf_path = images_to_pdf(image_files, cancel_event=self._cancel_conversions)
                    converted.append((pdf_path, image_files))
                except InterruptedError:
                    break
                except UnreadableImagesError as error:
                    unreadable.extend(error.paths)
                except Exception:  # every failure must reach the main loop, or nothing reports it
                    logger.exception("Failed to convert images to PDF")
                    other_failure = True
            if conversion.remove_sources:
                for path in (path for group in conversion.groups for path in group):
                    remove_file(path)
            GLib.idle_add(self._deliver, conversion, converted, unreadable, other_failure)

    def _deliver(
        self,
        conversion: _Conversion,
        converted: list[tuple[str, list[str]]],
        unreadable: list[str],
        other_failure: bool,
    ) -> bool:
        """Queue one conversion's PDFs, or remove them once the queue is gone."""
        self._undelivered -= 1
        self._pending_images.difference_update(
            os.path.realpath(path) for group in conversion.groups for path in group
        )
        if self._closed:
            for pdf_path, _image_files in converted:
                remove_file(pdf_path)
            return GLib.SOURCE_REMOVE
        if not self._undelivered:
            self._show_converting(False)
        if not self._is_queue_page():
            for pdf_path, _image_files in converted:
                remove_file(pdf_path)
            self._show_not_queued([path for group in conversion.groups for path in group])
            return GLib.SOURCE_REMOVE

        queued = 0
        for pdf_path, image_files in converted:
            if self._settings._add_generated_file(pdf_path, image_files[0], image_files):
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
        if conversion.on_done is not None:
            conversion.on_done(queued)
        return GLib.SOURCE_REMOVE

    def _show_not_queued(self, file_paths: list[str]) -> None:
        names = ", ".join(os.path.basename(path) for path in file_paths)
        logger.warning("Not queued while the queue is not shown: %s", names)
        self._show_toast(_("Go back to the queue to add {files}").format(files=names))


def _already_queued_message(paths: list[str]) -> str:
    """Name up to three files already queued, and count the rest, reason first:
    a toast cuts what does not fit."""
    names = ", ".join(os.path.basename(path) for path in paths[:3])
    if len(paths) > 3:
        rest = len(paths) - 3
        names = ngettext("{names} and {count} more", "{names} and {count} more", rest).format(
            names=names, count=rest
        )
    return _("Already in the queue: {files}").format(files=names)
