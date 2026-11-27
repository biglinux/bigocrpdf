"""Screen capture through the desktop portal or an installed tool (Spectacle,
GNOME Screenshot, Flameshot), and OCR of the captured or opened image.
"""

import math
import os
import secrets
import shutil
import stat
import subprocess
import tempfile
import threading
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from urllib.parse import unquote, urlparse

import numpy as np
from gi.repository import Gio, GLib
from PIL import Image, ImageOps, UnidentifiedImageError

from bigocrpdf.services.ocr import ppocr_native
from bigocrpdf.services.ocr.config import (
    DEFAULT_MAX_IMAGE_MEGAPIXELS,
    OCRConfig,
)
from bigocrpdf.services.ocr.ppocr_native import OCR_IMAGE_SUFFIX
from bigocrpdf.services.ocr.text_formatting_controller import (
    TextFormattingController,
)
from bigocrpdf.utils.i18n import _
from bigocrpdf.utils.logger import logger
from bigocrpdf.utils.pdf_utils import is_jpeg, open_jpeg_within, safe_image_formats
from bigocrpdf.utils.temp_manager import mkstemp as tm_mkstemp
from bigocrpdf.utils.temp_manager import remove_file as tm_remove


class PortalCaptureStatus(StrEnum):
    """Terminal state of a screenshot portal attempt."""

    SUCCESS = "success"
    CANCELLED = "cancelled"
    FAILED = "failed"
    UNAVAILABLE = "unavailable"


class CliCaptureStatus(StrEnum):
    """Terminal state of one command-line screenshot attempt."""

    SUCCESS = "success"
    CANCELLED = "cancelled"
    FAILED = "failed"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True)
class PortalCaptureResult:
    """Portal state plus the borrowed path returned on success."""

    status: PortalCaptureStatus
    path: str | None = None


class ImageOcrStatus(StrEnum):
    """Terminal state of one image OCR request."""

    SUCCESS = "success"
    EMPTY = "empty"
    CANCELLED = "cancelled"
    ERROR = "error"


@dataclass(frozen=True)
class ImageOcrOutcome:
    """Text or actionable failure state returned to the request owner."""

    status: ImageOcrStatus
    text: str | None = None
    message: str | None = None
    # What the OCR engine itself reported, shown for copying.
    detail: str | None = None
    # What failed, when it was not reading the text.
    heading: str | None = None


class ImageInputError(ValueError):
    """Raised when an untrusted image cannot be decoded within safety limits."""


class ImageOcrCancelled(Exception):
    """Raised inside a worker when its request owner cancels the operation."""


class ImageOcrRequest:
    """Thread-safe cancellation and subprocess ownership for one image OCR job."""

    def __init__(self) -> None:
        self._cancelled = threading.Event()
        self._lock = threading.RLock()
        self._process: subprocess.Popen | None = None
        self._portal_connection = None
        self._portal_handle: str | None = None
        self._done = False
        self.cancellable = Gio.Cancellable()

    @property
    def cancel_event(self) -> threading.Event:
        """Set on cancel; an OCR worker given it stops its request in flight."""
        return self._cancelled

    @property
    def is_cancelled(self) -> bool:
        """Whether the owner requested cancellation."""
        return self._cancelled.is_set()

    def raise_if_cancelled(self) -> None:
        """Stop worker code at the next cooperative cancellation point."""
        if self.is_cancelled:
            raise ImageOcrCancelled

    def bind_process(self, process: subprocess.Popen) -> None:
        """Attach a child process so cancellation can terminate it."""
        with self._lock:
            self._process = process
            should_terminate = self._cancelled.is_set() or self._done
        if should_terminate:
            self._terminate_process(process)

    def unbind_process(self, process: subprocess.Popen) -> None:
        """Detach a child process if it is still the active one."""
        with self._lock:
            if self._process is process:
                self._process = None

    def bind_portal(self, connection, handle: str) -> None:
        """Attach the XDG request object so cancellation can close it."""
        with self._lock:
            self._portal_connection = connection
            self._portal_handle = handle
            should_close = self._cancelled.is_set() or self._done
        if should_close:
            self._close_portal_request(connection, handle)

    def unbind_portal(self, handle: str) -> None:
        """Detach a portal request after its terminal response."""
        with self._lock:
            if self._portal_handle == handle:
                self._portal_connection = None
                self._portal_handle = None

    def close_portal(self) -> None:
        """Close the currently attached portal request without cancelling the job."""
        with self._lock:
            connection = self._portal_connection
            handle = self._portal_handle
        if connection is not None and handle:
            self._close_portal_request(connection, handle)

    def cancel(self) -> None:
        """Cancel once and promptly signal every currently owned operation."""
        with self._lock:
            if self._done or self._cancelled.is_set():
                return
            self._cancelled.set()
            process = self._process
            connection = self._portal_connection
            handle = self._portal_handle

        self.cancellable.cancel()
        if process is not None:
            self._terminate_process(process)
        if connection is not None and handle:
            self._close_portal_request(connection, handle)

    def complete(self) -> bool:
        """Mark terminal, release references, and report whether cancel won."""
        with self._lock:
            was_cancelled = self._cancelled.is_set()
            self._done = True
            self._process = None
            self._portal_connection = None
            self._portal_handle = None
            return was_cancelled

    @staticmethod
    def _terminate_process(process: subprocess.Popen) -> None:
        try:
            if process.poll() is None:
                process.terminate()
        except OSError as e:
            logger.debug(f"Could not terminate cancelled image OCR worker: {e}")

    @staticmethod
    def _close_portal_request(connection, handle: str) -> None:
        try:
            connection.call(
                "org.freedesktop.portal.Desktop",
                handle,
                "org.freedesktop.portal.Request",
                "Close",
                None,
                None,
                Gio.DBusCallFlags.NONE,
                -1,
                None,
                None,
                None,
            )
        except (GLib.Error, OSError, TypeError) as e:
            logger.debug(f"Could not close image capture portal request: {e}")


MAX_IMAGE_FILE_BYTES = 192 * 1024 * 1024
DIRECT_IMAGE_HARD_MAX_MEGAPIXELS = 24.0


def _image_ocr_formats() -> tuple[str, ...]:
    """The page-image allowlist without JPEG 2000, which image OCR does not accept."""
    return tuple(name for name in safe_image_formats() if name != "JPEG2000")


def get_supported_image_extensions() -> frozenset[str]:
    """Return extensions backed by the safe runtime decoder allowlist."""
    formats = frozenset(_image_ocr_formats())
    return frozenset(
        extension
        for extension, image_format in Image.registered_extensions().items()
        if image_format in formats
    )


@dataclass(frozen=True)
class _ImageProcessJob:
    """One request owned by the bounded latest-image worker lane."""

    image_path: str | None
    config: OCRConfig
    callback: Callable[[ImageOcrOutcome], None]
    on_processing: Callable[[], None] | None
    request: ImageOcrRequest


class ScreenCaptureService:
    """Captures screen regions and reads the text in them, or in image files."""

    def __init__(self) -> None:
        """Create one bounded, latest-only lane for direct image OCR."""
        self._image_lane_lock = threading.Lock()
        self._image_lane_pending: _ImageProcessJob | None = None
        self._image_lane_active: _ImageProcessJob | None = None
        self._image_lane_thread: threading.Thread | None = None
        self._image_lane_stopping = False

    def process_image_file(
        self,
        image_path: str,
        callback: Callable[[ImageOcrOutcome], None],
        on_processing: Callable[[], None] | None = None,
        config: OCRConfig | None = None,
    ) -> ImageOcrRequest:
        """Read the text in an existing image file.

        Args:
            image_path: Path to the image file
            callback: Receives the ImageOcrOutcome on the main loop
            on_processing: Optional callback invoked when processing starts
        """
        return self._queue_image_job(
            image_path=image_path,
            config=config or OCRConfig(),
            callback=callback,
            on_processing=on_processing,
        )

    def _queue_image_job(
        self,
        *,
        image_path: str | None,
        config: OCRConfig,
        callback: Callable[[ImageOcrOutcome], None],
        on_processing: Callable[[], None] | None,
    ) -> ImageOcrRequest:
        """Queue one direct-image or capture request on the shared bounded lane."""
        request = ImageOcrRequest()
        job = _ImageProcessJob(
            image_path=image_path,
            config=config,
            callback=callback,
            on_processing=on_processing,
            request=request,
        )
        superseded: _ImageProcessJob | None = None
        active: _ImageProcessJob | None = None
        thread_to_start: threading.Thread | None = None
        rejected = False
        with self._image_lane_lock:
            if self._image_lane_stopping:
                rejected = True
            else:
                superseded = self._image_lane_pending
                active = self._image_lane_active
                self._image_lane_pending = job
                if self._image_lane_thread is None:
                    thread_to_start = threading.Thread(
                        target=self._run_image_lane,
                        daemon=True,
                    )
                    self._image_lane_thread = thread_to_start

        if active is not None:
            active.request.cancel()
        if superseded is not None:
            self._cancel_queued_image_job(superseded)
        if rejected:
            self._cancel_queued_image_job(job)
        elif thread_to_start is not None:
            try:
                thread_to_start.start()
            except BaseException:
                with self._image_lane_lock:
                    if self._image_lane_thread is thread_to_start:
                        self._image_lane_thread = None
                    if self._image_lane_pending is job:
                        self._image_lane_pending = None
                request.complete()
                raise
        return request

    def _run_image_lane(self) -> None:
        """Run at most one decoder while retaining only the newest queued job."""
        while True:
            with self._image_lane_lock:
                job = self._image_lane_pending
                self._image_lane_pending = None
                if job is None:
                    self._image_lane_thread = None
                    return
                self._image_lane_active = job

            try:
                if job.image_path is None:
                    self._run_capture_thread(
                        job.config,
                        job.callback,
                        job.on_processing,
                        job.request,
                    )
                else:
                    self._run_image_process(
                        job.image_path,
                        job.config,
                        job.callback,
                        job.on_processing,
                        job.request,
                    )
            finally:
                with self._image_lane_lock:
                    if self._image_lane_active is job:
                        self._image_lane_active = None

    def _cancel_queued_image_job(self, job: _ImageProcessJob) -> None:
        """Complete a job that was superseded before its worker could start."""
        job.request.cancel()
        job.request.complete()
        self._invoke_callback(
            job.callback,
            ImageOcrOutcome(ImageOcrStatus.CANCELLED),
        )

    def shutdown(self, *, wait: bool = False) -> None:
        """Reject new image jobs and cancel active and queued work."""
        with self._image_lane_lock:
            self._image_lane_stopping = True
            active = self._image_lane_active
            pending = self._image_lane_pending
            self._image_lane_pending = None
            worker = self._image_lane_thread

        if active is not None:
            active.request.cancel()
        if pending is not None:
            self._cancel_queued_image_job(pending)
        if wait and worker is not None and worker is not threading.current_thread():
            worker.join()

    def _run_image_process(
        self,
        image_path: str,
        config: OCRConfig,
        callback: Callable[[ImageOcrOutcome], None],
        on_processing: Callable[[], None] | None,
        request: ImageOcrRequest | None = None,
    ) -> None:
        """Execute the image processing in a thread."""
        request = request or ImageOcrRequest()
        try:
            request.raise_if_cancelled()
            self._invoke_processing_callback(on_processing)
            outcome = self._extract_text_result(image_path, config, request=request)
        except ImageOcrCancelled:
            outcome = ImageOcrOutcome(ImageOcrStatus.CANCELLED)
        except Exception as e:
            logger.exception("Image OCR worker error")
            outcome = ImageOcrOutcome(
                ImageOcrStatus.ERROR,
                message=_("OCR processing failed."),
                detail=str(e),
            )
        if request.complete():
            outcome = ImageOcrOutcome(ImageOcrStatus.CANCELLED)
        self._invoke_callback(callback, outcome)

    def capture_screen_region(
        self,
        callback: Callable[[ImageOcrOutcome], None],
        on_processing: Callable[[], None] | None = None,
        config: OCRConfig | None = None,
    ) -> ImageOcrRequest:
        """Capture a region of the screen and extract text from it.

        Args:
            callback: Receives the ImageOcrOutcome on the main loop
            on_processing: Optional callback invoked when processing starts
        """
        return self._queue_image_job(
            image_path=None,
            config=config or OCRConfig(),
            callback=callback,
            on_processing=on_processing,
        )

    def _run_capture_thread(
        self,
        config: OCRConfig,
        callback: Callable[[ImageOcrOutcome], None],
        on_processing: Callable[[], None] | None,
        request: ImageOcrRequest | None = None,
    ) -> None:
        """Execute the capture and OCR process in a thread."""
        request = request or ImageOcrRequest()
        temp_path = None
        outcome: ImageOcrOutcome
        try:
            # Generate a tracked temporary file path
            fd, temp_path = tm_mkstemp(suffix=".png", prefix="bigocrpdf_capture_")
            os.close(fd)

            request.raise_if_cancelled()
            failure = self._capture_into_owned_file(temp_path, request)
            request.raise_if_cancelled()

            if failure is not None:
                outcome = failure
            # An empty file is a screenshot the person cancelled
            elif os.path.exists(temp_path) and os.path.getsize(temp_path) > 0:
                self._invoke_processing_callback(on_processing)
                outcome = self._extract_text_result(temp_path, config, request=request)
            else:
                outcome = ImageOcrOutcome(ImageOcrStatus.CANCELLED)

        except ImageOcrCancelled:
            outcome = ImageOcrOutcome(ImageOcrStatus.CANCELLED)
        except ImageInputError as e:
            logger.warning(f"Rejected captured image: {e}")
            outcome = ImageOcrOutcome(ImageOcrStatus.ERROR, message=str(e))
        except Exception:
            logger.exception("Screenshot capture error")
            outcome = ImageOcrOutcome(
                ImageOcrStatus.ERROR,
                message=_("Screen capture failed. Please try again or open an image file."),
                heading=_("Could not capture the screen"),
            )
        finally:
            if temp_path:
                self._cleanup_temp_file(temp_path)

        if request.complete():
            outcome = ImageOcrOutcome(ImageOcrStatus.CANCELLED)
        self._invoke_callback(callback, outcome)

    @staticmethod
    def _prefers_native_capture_tool() -> bool:
        """Whether this desktop's own screenshot tool beats the portal for a region."""
        return "kde" in os.environ.get("XDG_CURRENT_DESKTOP", "").lower()

    def _capture_into_owned_file(
        self,
        temp_path: str,
        request: ImageOcrRequest,
    ) -> ImageOcrOutcome | None:
        """Capture a screen region into an owned file, reporting None on success.

        On KDE, `spectacle --region --background` opens the region selector directly
        and writes exactly the file we ask for. The portal's interactive mode there
        opens a dialog that defaults to a full-screen grab with the pointer drawn in,
        which costs several clicks and burns the cursor into the OCR input, so the
        portal runs second. Everywhere else the portal leads, because it is the only
        backend that works from inside a sandbox.
        """
        backends = [self._capture_with_cli_tools, self._capture_via_portal_into]
        if not self._prefers_native_capture_tool():
            backends.reverse()

        status = CliCaptureStatus.UNAVAILABLE
        for backend in backends:
            request.raise_if_cancelled()
            status = backend(temp_path, request)
            if status != CliCaptureStatus.UNAVAILABLE:
                break
        return self._outcome_for_capture_status(status)

    def _capture_via_portal_into(
        self,
        temp_path: str,
        request: ImageOcrRequest,
    ) -> CliCaptureStatus:
        """Run the portal backend and land its borrowed image in our owned file."""
        result = self._capture_via_portal(request)
        if result.status != PortalCaptureStatus.SUCCESS:
            # Both enums are StrEnums over the same terminal states.
            return CliCaptureStatus(result.status)
        if not result.path:
            return CliCaptureStatus.FAILED
        self._copy_owned_image_file(result.path, temp_path)
        return CliCaptureStatus.SUCCESS

    @staticmethod
    def _outcome_for_capture_status(status: CliCaptureStatus) -> ImageOcrOutcome | None:
        """Map a terminal capture status to the outcome to report, None when captured."""
        if status == CliCaptureStatus.SUCCESS:
            return None
        if status == CliCaptureStatus.CANCELLED:
            return ImageOcrOutcome(ImageOcrStatus.CANCELLED)
        if status == CliCaptureStatus.UNAVAILABLE:
            return ImageOcrOutcome(
                ImageOcrStatus.ERROR,
                message=_(
                    "No screenshot tool available. Please install spectacle, "
                    "gnome-screenshot, or flameshot."
                ),
                heading=_("Could not capture the screen"),
            )
        return ImageOcrOutcome(
            ImageOcrStatus.ERROR,
            message=_("Screen capture failed. Please try again or open an image file."),
            heading=_("Could not capture the screen"),
        )

    @staticmethod
    def _is_portal_unavailable_error(error: Exception) -> bool:
        """Return whether D-Bus reports that the screenshot portal is absent."""
        matches = getattr(error, "matches", None)
        if not callable(matches):
            return False

        unavailable_dbus_codes = (
            "SERVICE_UNKNOWN",
            "NAME_HAS_NO_OWNER",
            "SPAWN_SERVICE_NOT_FOUND",
            "UNKNOWN_INTERFACE",
            "UNKNOWN_METHOD",
            "UNKNOWN_OBJECT",
            "NO_SERVER",
        )
        try:
            dbus_domain = Gio.DBusError.quark()
            for code_name in unavailable_dbus_codes:
                code = getattr(Gio.DBusError, code_name, None)
                if code is not None and matches(dbus_domain, code):
                    return True
        except (AttributeError, TypeError, ValueError):
            pass

        unavailable_io_codes = (
            "NOT_FOUND",
            "CONNECTION_REFUSED",
            "HOST_UNREACHABLE",
        )
        try:
            io_domain = Gio.io_error_quark()
            for code_name in unavailable_io_codes:
                code = getattr(Gio.IOErrorEnum, code_name, None)
                if code is not None and matches(io_domain, code):
                    return True
        except (AttributeError, TypeError, ValueError):
            pass
        return False

    def _capture_via_portal(
        self,
        request: ImageOcrRequest | None = None,
    ) -> PortalCaptureResult:
        """Attempt screenshot via XDG Desktop Portal (Flatpak-safe).

        Returns:
            Terminal portal state and a borrowed path on success.
        """
        connection = None
        subscription_id = 0
        request = request or ImageOcrRequest()
        active_handle: str | None = None
        try:
            request.raise_if_cancelled()
            connection = Gio.bus_get_sync(
                Gio.BusType.SESSION,
                request.cancellable,
            )
            unique_name = connection.get_unique_name()
            if not unique_name:
                return PortalCaptureResult(PortalCaptureStatus.UNAVAILABLE)

            sender = unique_name.removeprefix(":").replace(".", "_")
            handle_token = f"bigocrpdf_{secrets.token_hex(8)}"
            expected_handle = f"/org/freedesktop/portal/desktop/request/{sender}/{handle_token}"
            active_handle = expected_handle
            request.bind_portal(connection, expected_handle)
            response_event = threading.Event()
            response_payload: dict[str, object] = {}

            def on_response(
                _connection,
                _sender_name,
                _object_path,
                _interface_name,
                _signal_name,
                parameters,
            ) -> None:
                response, results = parameters.unpack()
                response_payload["response"] = int(response)
                response_payload["results"] = results
                response_event.set()

            subscription_id = connection.signal_subscribe(
                "org.freedesktop.portal.Desktop",
                "org.freedesktop.portal.Request",
                "Response",
                expected_handle,
                None,
                Gio.DBusSignalFlags.NONE,
                on_response,
            )
            proxy = Gio.DBusProxy.new_sync(
                connection,
                Gio.DBusProxyFlags.NONE,
                None,
                "org.freedesktop.portal.Desktop",
                "/org/freedesktop/portal/desktop",
                "org.freedesktop.portal.Screenshot",
                request.cancellable,
            )
            result = proxy.call_sync(
                "Screenshot",
                GLib.Variant(
                    "(sa{sv})",
                    (
                        "",
                        {
                            "handle_token": GLib.Variant("s", handle_token),
                            "interactive": GLib.Variant("b", True),
                        },
                    ),
                ),
                Gio.DBusCallFlags.NONE,
                60000,
                request.cancellable,
            )
            if not result:
                return PortalCaptureResult(PortalCaptureStatus.FAILED)

            returned_handle = result.unpack()[0]
            if returned_handle != expected_handle and not response_event.is_set():
                request.unbind_portal(expected_handle)
                active_handle = returned_handle
                request.bind_portal(connection, returned_handle)
                connection.signal_unsubscribe(subscription_id)
                subscription_id = connection.signal_subscribe(
                    "org.freedesktop.portal.Desktop",
                    "org.freedesktop.portal.Request",
                    "Response",
                    returned_handle,
                    None,
                    Gio.DBusSignalFlags.NONE,
                    on_response,
                )

            if not self._wait_for_portal_response(response_event, request):
                return PortalCaptureResult(PortalCaptureStatus.FAILED)
            return self._portal_response_result(response_payload)
        except ImageOcrCancelled:
            return PortalCaptureResult(PortalCaptureStatus.CANCELLED)
        except Exception as e:  # noqa: BLE001  # any portal failure falls back to the CLI tools
            return self._portal_error_result(e, request)
        finally:
            if connection is not None and subscription_id:
                connection.signal_unsubscribe(subscription_id)
            if active_handle:
                request.unbind_portal(active_handle)

    def _portal_error_result(
        self, error: Exception, request: ImageOcrRequest
    ) -> PortalCaptureResult:
        """The capture result a failed portal exchange stands for."""
        if request.is_cancelled:
            return PortalCaptureResult(PortalCaptureStatus.CANCELLED)
        if self._is_portal_unavailable_error(error):
            logger.debug(f"XDG Portal screenshot service unavailable: {error}")
            return PortalCaptureResult(PortalCaptureStatus.UNAVAILABLE)
        logger.warning(f"XDG Portal screenshot request failed: {error}")
        return PortalCaptureResult(PortalCaptureStatus.FAILED)

    @staticmethod
    def _wait_for_portal_response(
        response_event: threading.Event, request: ImageOcrRequest
    ) -> bool:
        """Wait up to 60 s for the portal's Response signal; closes the request on timeout.

        Raises ImageOcrCancelled when the request is cancelled while waiting.
        """
        deadline = time.monotonic() + 60
        while not response_event.wait(0.1):
            request.raise_if_cancelled()
            if time.monotonic() >= deadline:
                logger.warning("XDG Portal screenshot request timed out")
                request.close_portal()
                return False
        request.raise_if_cancelled()
        return True

    @staticmethod
    def _portal_response_result(response_payload: dict[str, object]) -> PortalCaptureResult:
        """The capture result a portal Response carries: a local file URI on success."""
        response = response_payload.get("response")
        if response == 1:
            return PortalCaptureResult(PortalCaptureStatus.CANCELLED)
        if response != 0:
            return PortalCaptureResult(PortalCaptureStatus.FAILED)

        results = response_payload.get("results")
        if not isinstance(results, dict):
            return PortalCaptureResult(PortalCaptureStatus.FAILED)
        uri_value = results.get("uri")
        if uri_value is None:
            return PortalCaptureResult(PortalCaptureStatus.FAILED)
        uri = uri_value.unpack() if hasattr(uri_value, "unpack") else uri_value
        if not isinstance(uri, str):
            return PortalCaptureResult(PortalCaptureStatus.FAILED)
        parsed = urlparse(uri)
        if parsed.scheme != "file" or parsed.hostname not in (None, "", "localhost"):
            return PortalCaptureResult(PortalCaptureStatus.FAILED)
        return PortalCaptureResult(PortalCaptureStatus.SUCCESS, unquote(parsed.path))

    def _capture_with_cli_tools(
        self,
        temp_path: str,
        request: ImageOcrRequest | None = None,
    ) -> CliCaptureStatus:
        """Capture screen using CLI tools (spectacle, gnome-screenshot, flameshot).

        Args:
            temp_path: The path where the screenshot should be saved.

        Returns:
            Explicit success, cancellation, failure, or unavailability.
        """
        try:
            commands = self._get_screenshot_commands(temp_path)
            return self._try_screenshot_tools(
                commands,
                temp_path,
                request or ImageOcrRequest(),
            )
        except (OSError, subprocess.SubprocessError) as e:
            logger.error(f"Screenshot capture error: {e}")
            return CliCaptureStatus.FAILED

    def _get_screenshot_commands(self, temp_path: str) -> list[list[str]]:
        """Get ordered list of screenshot commands based on desktop environment.

        Args:
            temp_path: The path where the screenshot should be saved.

        Returns:
            List of command arrays to try in order.
        """
        desktop = os.environ.get("XDG_CURRENT_DESKTOP", "").lower()

        if "kde" in desktop:
            return [
                ["spectacle", "-r", "-b", "-n", "-o", temp_path],
                ["flameshot", "gui", "--raw"],
                ["gnome-screenshot", "-a", "-f", temp_path],
            ]
        return [
            ["gnome-screenshot", "-a", "-f", temp_path],
            ["flameshot", "gui", "--raw"],
            ["spectacle", "-r", "-b", "-n", "-o", temp_path],
        ]

    def _try_screenshot_tools(
        self,
        commands: list[list[str]],
        temp_path: str,
        request: ImageOcrRequest | None = None,
    ) -> CliCaptureStatus:
        """Try each screenshot tool until one succeeds or is cancelled.

        Args:
            commands: List of command arrays to try.
            temp_path: The path where the screenshot should be saved.

        Returns:
            Aggregate terminal status for the ordered fallback chain.
        """
        request = request or ImageOcrRequest()
        attempted_failure = False
        for cmd in commands:
            request.raise_if_cancelled()
            result = self._try_single_tool(cmd, temp_path, request)
            if result in (CliCaptureStatus.SUCCESS, CliCaptureStatus.CANCELLED):
                return result
            if result == CliCaptureStatus.FAILED:
                attempted_failure = True
        if attempted_failure:
            return CliCaptureStatus.FAILED
        return CliCaptureStatus.UNAVAILABLE

    def _try_single_tool(
        self,
        cmd: list[str],
        temp_path: str,
        request: ImageOcrRequest | None = None,
    ) -> CliCaptureStatus:
        """Try to execute a single screenshot tool.

        Args:
            cmd: Command array to execute.
            temp_path: The path where the screenshot should be saved.

        Returns:
            Explicit terminal state for this tool attempt.
        """
        request = request or ImageOcrRequest()
        try:
            self._truncate_capture_destination(temp_path)
            if cmd[0] == "flameshot":
                return self._run_flameshot(cmd, temp_path, request)
            return self._run_standard_tool(cmd, temp_path, request)
        except FileNotFoundError:
            return CliCaptureStatus.UNAVAILABLE
        except subprocess.TimeoutExpired:
            logger.warning(f"Screenshot tool {cmd[0]} timed out.")
            return CliCaptureStatus.FAILED
        except (OSError, subprocess.SubprocessError) as e:
            logger.warning(f"Error running screenshot tool {cmd[0]}: {e}")
            return CliCaptureStatus.FAILED

    @staticmethod
    def _truncate_capture_destination(temp_path: str) -> None:
        """Clear partial output before another screenshot tool owns the file."""
        flags = os.O_WRONLY | os.O_TRUNC | getattr(os, "O_CLOEXEC", 0)
        flags |= getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(temp_path, flags)
        os.close(fd)

    def _run_capture_tool(
        self, cmd: list[str], request: ImageOcrRequest
    ) -> tuple[int, bytes, bytes] | None:
        """Exit status, stdout and stderr of a screenshot tool, or None when it timed out.

        The request can cancel the tool while it runs; a tool past its timeout is
        killed and reaped.
        """
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        request.bind_process(proc)
        try:
            stdout, stderr = self._communicate_process(proc, request, timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            return None
        finally:
            request.unbind_process(proc)
        return proc.returncode, stdout, stderr

    def _run_flameshot(
        self,
        cmd: list[str],
        temp_path: str,
        request: ImageOcrRequest | None = None,
    ) -> CliCaptureStatus:
        """Run flameshot and save output to file.

        Args:
            cmd: Flameshot command array.
            temp_path: The path where the screenshot should be saved.

        Returns:
            Explicit result based on exit status and emitted PNG bytes.
        """
        finished = self._run_capture_tool(cmd, request or ImageOcrRequest())
        if finished is None:
            return CliCaptureStatus.FAILED
        returncode, stdout, stderr = finished
        if returncode == 0 and stdout:
            with open(temp_path, "wb") as f:
                f.write(stdout)
            return CliCaptureStatus.SUCCESS
        if returncode in {0, 2}:
            return CliCaptureStatus.CANCELLED
        logger.debug(f"Flameshot exited with code {returncode}: {stderr.decode().strip()}")
        return CliCaptureStatus.FAILED

    def _run_standard_tool(
        self,
        cmd: list[str],
        temp_path: str,
        request: ImageOcrRequest | None = None,
    ) -> CliCaptureStatus:
        """Run a standard screenshot tool (spectacle, gnome-screenshot).

        Args:
            cmd: Command array to execute.

        Returns:
            Explicit result based on availability, exit status, and output.
        """
        tool_name = cmd[0]
        if shutil.which(tool_name) is None:
            return CliCaptureStatus.UNAVAILABLE

        finished = self._run_capture_tool(cmd, request or ImageOcrRequest())
        if finished is None:
            return CliCaptureStatus.FAILED
        returncode, _stdout, stderr = finished
        # Spectacle has been observed to crash on exit after writing a complete PNG,
        # so the bytes on disk decide the outcome before the exit status does.
        if os.path.getsize(temp_path) > 0:
            return CliCaptureStatus.SUCCESS
        if returncode != 0:
            logger.debug(f"{tool_name} exited with code {returncode}: {stderr.decode().strip()}")
            return CliCaptureStatus.FAILED
        return CliCaptureStatus.CANCELLED

    def _extract_text_result(
        self,
        image_path: str,
        config: OCRConfig,
        *,
        request: ImageOcrRequest | None = None,
    ) -> ImageOcrOutcome:
        """The text on an image, or a user-facing error for the request owner."""
        # OpenCV and the preprocessing steps load with the first image read,
        # not with the window.
        import cv2

        from bigocrpdf.services.ocr.preprocessor import ImagePreprocessor

        request = request or ImageOcrRequest()
        try:
            request.raise_if_cancelled()
            img = self._load_image_for_ocr(image_path, config, request=request)
            request.raise_if_cancelled()

            # One worker per request, at normal priority since someone waits
            # for it: the window stays open between requests, and the deskew
            # and dewarp steps ask the same worker to detect.
            worker = ppocr_native.Worker(ppocr_native.worker_command(config), request.cancel_event)
            try:
                # Geometric corrections only; color enhancements stay off to
                # preserve the source for OCR.
                img = ImagePreprocessor(
                    config, ppocr_native.Detector(request.cancel_event, worker)
                ).process(img, cancel_check=request.raise_if_cancelled)
                request.raise_if_cancelled()
                with ppocr_native.temp_file(OCR_IMAGE_SUFFIX) as ocr_path:
                    if not cv2.imwrite(ocr_path, img):
                        logger.error("Failed to write the preprocessed image")
                        return ImageOcrOutcome(
                            ImageOcrStatus.ERROR, message=_("Could not prepare the image for OCR.")
                        )
                    results = ppocr_native.ocr_results(worker.recognize(ocr_path))
            except InterruptedError:
                request.raise_if_cancelled()
                raise
            except (ppocr_native.ReadError, ppocr_native.ProtocolError) as e:
                logger.error(f"OCR worker failed: {e}")
                return ImageOcrOutcome(
                    ImageOcrStatus.ERROR,
                    message=_(
                        "The OCR engine stopped with an error. If the details name "
                        "a model file, reinstall the {package} package."
                    ).format(package=ppocr_native.WORKER),
                    detail=str(e),
                )
            finally:
                worker.close()

            logger.info(f"OCR found {len(results)} text regions")
            # Reuse the pipeline formatter so a capture and a page of the same
            # layout produce the same lines, columns, and paragraphs.
            text = TextFormattingController(config).format(results, float(img.shape[1]))
            if text.strip():
                return ImageOcrOutcome(ImageOcrStatus.SUCCESS, text=text)
            return ImageOcrOutcome(ImageOcrStatus.EMPTY)

        except ImageOcrCancelled:
            raise
        except FileNotFoundError:
            logger.error(f"{ppocr_native.WORKER} not found")
            return ImageOcrOutcome(
                ImageOcrStatus.ERROR,
                message=_("OCR engine not available. Please check your installation."),
            )
        except ImageInputError as e:
            logger.warning(f"Rejected image input: {e}")
            return ImageOcrOutcome(ImageOcrStatus.ERROR, message=str(e))
        except (OSError, subprocess.SubprocessError, ValueError) as e:
            logger.error(f"OCR processing error: {e}")
            return ImageOcrOutcome(
                ImageOcrStatus.ERROR, message=_("OCR processing failed."), detail=str(e)
            )

    @staticmethod
    def _communicate_process(
        process: subprocess.Popen,
        request: ImageOcrRequest,
        *,
        timeout: float,
    ) -> tuple:
        """Communicate in short waits so cancellation interrupts child work."""
        deadline = time.monotonic() + timeout
        while True:
            if request.is_cancelled:
                ScreenCaptureService._reap_cancelled_process(process)
                raise ImageOcrCancelled
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise subprocess.TimeoutExpired(process.args, timeout)
            try:
                return process.communicate(timeout=min(0.2, remaining))
            except subprocess.TimeoutExpired:
                continue

    @staticmethod
    def _reap_cancelled_process(process: subprocess.Popen) -> None:
        """Drain and reap a process after the owner already sent SIGTERM."""
        try:
            process.communicate(timeout=1)
        except subprocess.TimeoutExpired:
            process.kill()
            process.communicate()
        except OSError as e:
            logger.debug(f"Could not reap cancelled image OCR worker: {e}")

    @staticmethod
    def _load_image_for_ocr(
        image_path: str,
        config: OCRConfig,
        *,
        request: ImageOcrRequest | None = None,
    ) -> np.ndarray:
        """Snapshot and decode one bounded still image into OpenCV BGR order."""
        import cv2

        request = request or ImageOcrRequest()
        request.raise_if_cancelled()
        canonical_path = os.path.realpath(image_path)
        open_flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
        open_flags |= getattr(os, "O_NOFOLLOW", 0)
        open_flags |= getattr(os, "O_NONBLOCK", 0)

        try:
            fd = os.open(canonical_path, open_flags)
        except (OSError, ValueError) as e:
            raise ImageInputError(_("Could not load image file.")) from e

        try:
            source_stream = os.fdopen(fd, "rb")
        except OSError as e:
            os.close(fd)
            raise ImageInputError(_("Could not load image file.")) from e

        try:
            with source_stream, tempfile.TemporaryFile(mode="w+b") as image_snapshot:
                initial_stat = os.fstat(source_stream.fileno())
                if not stat.S_ISREG(initial_stat.st_mode):
                    raise ImageInputError(_("Could not load image file."))
                if initial_stat.st_size <= 0:
                    raise ImageInputError(_("Unsupported or corrupted image file."))
                if initial_stat.st_size > MAX_IMAGE_FILE_BYTES:
                    raise ImageInputError(_("Image file is too large to process safely."))

                ScreenCaptureService._copy_image_snapshot(
                    source_stream,
                    image_snapshot,
                    request=request,
                )
                request.raise_if_cancelled()
                ScreenCaptureService._ensure_unchanged_file(
                    initial_stat,
                    os.fstat(source_stream.fileno()),
                )
                image_snapshot.seek(0)

                safe_formats = _image_ocr_formats()
                if not safe_formats:
                    raise ImageInputError(_("No supported image decoder is available."))

                max_megapixels = float(config.max_image_megapixels)
                if not math.isfinite(max_megapixels) or max_megapixels <= 0:
                    max_megapixels = DEFAULT_MAX_IMAGE_MEGAPIXELS
                max_megapixels = min(
                    max_megapixels,
                    DIRECT_IMAGE_HARD_MAX_MEGAPIXELS,
                )
                max_pixels = int(max_megapixels * 1_000_000)
                # A camera JPEG over the limit decodes at a reduced scale.
                snapshot_is_jpeg = is_jpeg(image_snapshot)

                def open_snapshot() -> Image.Image:
                    if not snapshot_is_jpeg:
                        return Image.open(image_snapshot, formats=safe_formats)
                    try:
                        return open_jpeg_within(image_snapshot, max_pixels, max_pixels)[0]
                    except ValueError as e:
                        raise ImageInputError(
                            _("Image dimensions exceed the configured safety limit.")
                        ) from e

                with warnings.catch_warnings():
                    warnings.simplefilter("error", Image.DecompressionBombWarning)
                    try:
                        with open_snapshot() as probe:
                            ScreenCaptureService._validate_image_header(
                                probe,
                                max_pixels,
                                safe_formats,
                            )
                            probe.verify()

                        request.raise_if_cancelled()
                        image_snapshot.seek(0)

                        with open_snapshot() as source:
                            ScreenCaptureService._validate_image_header(
                                source,
                                max_pixels,
                                safe_formats,
                            )
                            request.raise_if_cancelled()
                            oriented = ImageOps.exif_transpose(source)
                            try:
                                pixels = ScreenCaptureService._image_to_rgb_array(
                                    oriented,
                                )
                            finally:
                                oriented.close()
                    except (
                        Image.DecompressionBombError,
                        Image.DecompressionBombWarning,
                        UnidentifiedImageError,
                        OSError,
                        SyntaxError,
                        ValueError,
                    ) as e:
                        if isinstance(e, ImageInputError):
                            raise
                        raise ImageInputError(_("Unsupported or corrupted image file.")) from e

        except ImageInputError:
            raise
        except OSError as e:
            raise ImageInputError(_("Could not load image file.")) from e

        return cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR)

    @staticmethod
    def _copy_owned_image_file(source_path: str, destination_path: str) -> None:
        """Copy a stable regular image into an already-owned bounded file."""
        canonical_source = os.path.realpath(source_path)
        source_flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
        source_flags |= getattr(os, "O_NOFOLLOW", 0)
        source_flags |= getattr(os, "O_NONBLOCK", 0)
        destination_flags = os.O_WRONLY | os.O_TRUNC | getattr(os, "O_CLOEXEC", 0)
        destination_flags |= getattr(os, "O_NOFOLLOW", 0)

        source_fd: int | None = None
        destination_fd: int | None = None
        try:
            source_fd = os.open(canonical_source, source_flags)
            destination_fd = os.open(destination_path, destination_flags)
        except OSError as e:
            for opened_fd in (source_fd, destination_fd):
                if opened_fd is not None:
                    os.close(opened_fd)
            raise ImageInputError(_("Could not load image file.")) from e

        assert source_fd is not None
        assert destination_fd is not None
        with (
            os.fdopen(source_fd, "rb") as source_stream,
            os.fdopen(destination_fd, "wb") as destination_stream,
        ):
            initial_stat = os.fstat(source_stream.fileno())
            if not stat.S_ISREG(initial_stat.st_mode) or initial_stat.st_size <= 0:
                raise ImageInputError(_("Could not load image file."))
            if initial_stat.st_size > MAX_IMAGE_FILE_BYTES:
                raise ImageInputError(_("Image file is too large to process safely."))
            ScreenCaptureService._copy_image_snapshot(
                source_stream,
                destination_stream,
            )
            ScreenCaptureService._ensure_unchanged_file(
                initial_stat,
                os.fstat(source_stream.fileno()),
            )

    @staticmethod
    def _copy_image_snapshot(
        source_stream,
        image_snapshot,
        *,
        request: ImageOcrRequest | None = None,
    ) -> None:
        """Copy a bounded input into a private, immutable decoding snapshot."""
        request = request or ImageOcrRequest()
        copied = 0
        while True:
            request.raise_if_cancelled()
            chunk = source_stream.read(min(1024 * 1024, MAX_IMAGE_FILE_BYTES + 1 - copied))
            if not chunk:
                break
            copied += len(chunk)
            if copied > MAX_IMAGE_FILE_BYTES:
                raise ImageInputError(_("Image file is too large to process safely."))
            image_snapshot.write(chunk)
        request.raise_if_cancelled()

    @staticmethod
    def _image_to_rgb_array(image: Image.Image) -> np.ndarray:
        """Composite transparency on white and return owned RGB pixels."""
        has_alpha = "A" in image.getbands() or "transparency" in image.info
        if not has_alpha:
            rgb_image = image if image.mode == "RGB" else image.convert("RGB")
            try:
                rgb_image.load()
                return np.asarray(rgb_image, dtype=np.uint8).copy()
            finally:
                if rgb_image is not image:
                    rgb_image.close()

        foreground = image.convert("RGBA")
        alpha = foreground.getchannel("A")
        foreground_rgb = foreground.convert("RGB")
        background = Image.new("RGB", foreground.size, (255, 255, 255))
        try:
            background.paste(foreground_rgb, (0, 0), alpha)
            background.load()
            return np.asarray(background, dtype=np.uint8).copy()
        finally:
            background.close()
            foreground_rgb.close()
            alpha.close()
            foreground.close()

    @staticmethod
    def _validate_image_header(
        image: Image.Image,
        max_pixels: int,
        safe_formats: tuple[str, ...],
    ) -> None:
        """Validate image metadata before allocating its pixel buffer."""
        if image.format not in safe_formats:
            raise ImageInputError(_("Unsupported image format."))
        width, height = image.size
        if width <= 0 or height <= 0:
            raise ImageInputError(_("Unsupported or corrupted image file."))
        if width * height > max_pixels:
            raise ImageInputError(_("Image dimensions exceed the configured safety limit."))
        try:
            image.seek(1)
        except EOFError:
            image.seek(0)
        else:
            raise ImageInputError(_("Animated or multi-page images are not supported."))

    @staticmethod
    def _ensure_unchanged_file(initial_stat: os.stat_result, current_stat: os.stat_result) -> None:
        """Reject in-place mutation while an untrusted image is decoded."""
        initial_identity = (
            initial_stat.st_dev,
            initial_stat.st_ino,
            initial_stat.st_size,
            initial_stat.st_mtime_ns,
            initial_stat.st_ctime_ns,
        )
        current_identity = (
            current_stat.st_dev,
            current_stat.st_ino,
            current_stat.st_size,
            current_stat.st_mtime_ns,
            current_stat.st_ctime_ns,
        )
        if current_identity != initial_identity:
            raise ImageInputError(
                _("Image file changed while it was being read. Please try again.")
            )

    def _cleanup_temp_file(self, path: str) -> None:
        """Clean up a tracked temporary file.

        Args:
            path: Path to the file to delete
        """
        if path:
            tm_remove(path)

    @staticmethod
    def _invoke_callback(
        callback: Callable[[ImageOcrOutcome], None],
        outcome: ImageOcrOutcome,
    ) -> None:
        """Schedule a request-owned callback with the result.

        Args:
            outcome: Explicit terminal request state
        """

        def callback_wrapper():
            callback(outcome)
            return False

        GLib.idle_add(callback_wrapper)

    @staticmethod
    def _invoke_processing_callback(callback: Callable[[], None] | None) -> None:
        """Schedule the request-owned processing callback."""
        if callback:

            def callback_wrapper():
                callback()
                return False

            GLib.idle_add(callback_wrapper)
