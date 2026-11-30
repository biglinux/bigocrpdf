"""Regression tests for editor actions that own undo snapshots."""

import dataclasses
import os
from types import MethodType, SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, call, patch

import gi
import pytest

gi.require_version("Adw", "1")
gi.require_version("Gdk", "4.0")
gi.require_version("Gtk", "4.0")
from gi.repository import Adw, Gdk, Gio, Gtk

from bigocrpdf.ui.pdf_editor.editor_help_controller import EditorHelpController
from bigocrpdf.ui.pdf_editor.editor_page_actions_mixin import EditorPageActionsMixin
from bigocrpdf.ui.pdf_editor.editor_tools_controller import EditorToolsController
from bigocrpdf.ui.pdf_editor.editor_window_layout import EditorWindowLayoutMixin
from bigocrpdf.ui.pdf_editor.page_grid import PageGrid
from bigocrpdf.ui.pdf_editor.page_model import PageState, PDFDocument
from bigocrpdf.ui.pdf_editor.page_thumbnail import PageThumbnail


def _write_in_worker(work, done) -> None:
    """The editor's counted file write, through the worker the test patches."""
    from bigocrpdf.ui.pdf_editor import page_thumbnail_export

    page_thumbnail_export.run_in_worker(work, done)


def _owner(document: PDFDocument, *, selected: set[int] | None = None) -> Any:
    thumbnails = [SimpleNamespace(page_state=page) for page in document.pages]
    owner = cast(
        Any,
        SimpleNamespace(
            _document=document,
            _page_grid=SimpleNamespace(
                thumbnails=thumbnails,
                selected_indices=selected or set(),
                refresh=MagicMock(),
                show_pages_transformed=MagicMock(),
                swap_pages_in_grid=MagicMock(),
            ),
            _push_undo=MagicMock(),
            _show_error=MagicMock(),
            _update_status_bar=MagicMock(),
            _saving=False,
            _set_saving=MagicMock(),
            _close_after_save=False,
            _close_prepared=False,
            _display_path=document.path,
            get_visible_dialog=lambda: None,
            _run_file_write=_write_in_worker,
            _close_when_written=MagicMock(),
            _quit_when_written=False,
        ),
    )
    owner._editing_locked = lambda: (
        owner._saving or owner._quit_when_written or owner._close_prepared
    )
    owner._handle_ctrl_shortcut = lambda keyval: EditorPageActionsMixin._handle_ctrl_shortcut(
        owner, keyval
    )
    return owner


def _counting_in_place():
    """Run the page count the editor hands its worker at once, in this thread."""
    return patch(
        "bigocrpdf.ui.pdf_editor.editor_page_actions_mixin.run_in_worker",
        side_effect=lambda work, deliver: deliver(work()),
    )


def test_rotate_and_flip_skip_invalid_or_deleted_targets() -> None:
    document = PDFDocument(path="source.pdf", total_pages=1)
    document.pages[0].deleted = True
    owner = _owner(document, selected={-1, 4})

    EditorPageActionsMixin._rotate_selected_pages(owner, 90)
    EditorPageActionsMixin._flip_selected_pages(owner)

    owner._push_undo.assert_not_called()
    assert document.modified is False
    assert document.pages[0].rotation == 0
    assert document.pages[0].flip_horizontal is False


def test_rotate_real_target_records_one_snapshot() -> None:
    document = PDFDocument(path="source.pdf", total_pages=1)
    owner = _owner(document, selected={0})

    EditorPageActionsMixin._rotate_selected_pages(owner, 90)

    owner._push_undo.assert_called_once_with()
    assert document.modified is True
    assert document.pages[0].rotation == 90


def test_add_files_records_snapshot_only_after_pages_are_discovered() -> None:
    document = PDFDocument(path="source.pdf", total_pages=1)
    owner = _owner(document)
    owner._add_counted_pages = MethodType(EditorPageActionsMixin._add_counted_pages, owner)
    renderer = MagicMock()
    renderer.get_page_count.side_effect = [0, 2]
    added = MagicMock()

    with (
        patch(
            "bigocrpdf.ui.pdf_editor.editor_page_actions_mixin.get_thumbnail_renderer",
            return_value=renderer,
        ),
        _counting_in_place(),
    ):
        EditorPageActionsMixin._add_files_to_document(
            owner, ["empty.pdf", "added.pdf"], on_added=added
        )

    added.assert_called_once_with(2)
    assert owner._set_saving.call_args_list == [call(True, "Adding pages…"), call(False)]
    owner._push_undo.assert_called_once_with()
    assert document.total_pages == 3
    assert [page.position for page in document.pages] == [0, 1, 2]
    assert [page.source_file for page in document.pages[1:]] == ["added.pdf", "added.pdf"]


def test_add_files_without_pages_does_not_record_snapshot() -> None:
    document = PDFDocument(path="source.pdf", total_pages=1)
    owner = _owner(document)
    owner._add_counted_pages = MethodType(EditorPageActionsMixin._add_counted_pages, owner)
    renderer = MagicMock()
    renderer.get_page_count.return_value = 0
    added = MagicMock()

    with (
        patch(
            "bigocrpdf.ui.pdf_editor.editor_page_actions_mixin.get_thumbnail_renderer",
            return_value=renderer,
        ),
        _counting_in_place(),
    ):
        EditorPageActionsMixin._add_files_to_document(owner, ["empty.pdf"], on_added=added)

    added.assert_called_once_with(0)
    owner._push_undo.assert_not_called()
    assert document.modified is False
    assert document.total_pages == 1


@pytest.mark.parametrize("lock", ["_saving", "_quit_when_written", "_close_prepared"])
def test_external_drop_refused_while_editing_is_locked(lock: str) -> None:
    """A worker holds the document, or the editor is closing: files dropped
    then would be added to edits the close discards."""
    document = PDFDocument(path="source.pdf", total_pages=1)
    owner = _owner(document)
    setattr(owner, lock, True)
    owner._add_files_to_document = MethodType(EditorPageActionsMixin._add_files_to_document, owner)

    with patch(
        "bigocrpdf.ui.pdf_editor.editor_page_actions_mixin._valid_external_drop_paths",
        return_value=["added.pdf"],
    ):
        handled = EditorPageActionsMixin._on_external_file_drop(
            owner, MagicMock(), MagicMock(), 0, 0
        )

    assert handled is False
    owner._set_saving.assert_not_called()
    owner._push_undo.assert_not_called()


def _refused(_paths, _origin, _on_added) -> bool:
    return False


def _read_without_pages(_paths, _origin, on_added) -> bool:
    on_added(0)
    return True


@pytest.mark.parametrize("add_files", [_refused, _read_without_pages])
def test_rejected_clipboard_texture_removes_owned_png(add_files) -> None:
    owner = _owner(PDFDocument(path="source.pdf", total_pages=1))
    clipboard = MagicMock()
    clipboard.read_texture_finish.return_value = MagicMock()
    owner._add_files_to_document = MagicMock(side_effect=add_files)
    owner._add_pasted_image = lambda encoded: EditorPageActionsMixin._add_pasted_image(
        owner, encoded
    )
    module = "bigocrpdf.ui.pdf_editor.editor_page_actions_mixin"

    with (
        patch(f"{module}.write_texture_as_tiff", return_value="/tmp/paste.tiff"),
        patch(f"{module}.run_in_worker", lambda work, done: done(work())),
        patch(f"{module}.remove_file") as remove_file,
    ):
        EditorPageActionsMixin._on_editor_clipboard_texture_ready(owner, clipboard, MagicMock())

    remove_file.assert_called_once_with("/tmp/paste.tiff")


def test_paste_without_image_or_pdf_says_so(monkeypatch) -> None:
    owner = _owner(PDFDocument(path="source.pdf", total_pages=1))
    owner._show_notification = MagicMock()
    clipboard = MagicMock()
    clipboard.get_formats.return_value.contain_gtype.return_value = False
    module = "bigocrpdf.ui.pdf_editor.editor_page_actions_mixin"
    monkeypatch.setattr(f"{module}.get_default_clipboard", lambda: clipboard)
    monkeypatch.setattr(f"{module}.offers_copied_files", lambda _formats: False)

    EditorPageActionsMixin._paste_from_clipboard(owner)

    assert owner._show_notification.call_args.args[0] == "No image or PDF in the clipboard"


def test_move_at_document_boundary_does_not_record_snapshot() -> None:
    document = PDFDocument(path="source.pdf", total_pages=2)
    owner = _owner(document, selected={0})

    EditorPageActionsMixin._move_selected_pages(owner, -1)

    owner._push_undo.assert_not_called()
    assert document.modified is False


def test_reverse_single_page_does_not_record_snapshot() -> None:
    document = PDFDocument(path="source.pdf", total_pages=1)
    owner = _owner(document)
    controller = EditorToolsController.__new__(EditorToolsController)
    controller._owner = owner

    controller.reverse(None, None)

    owner._push_undo.assert_not_called()
    assert document.modified is False


def test_reverse_preserves_unique_positions_for_excluded_pages() -> None:
    document = PDFDocument(path="source.pdf", total_pages=3)
    document.pages[1].deleted = True
    owner = _owner(document)
    controller = EditorToolsController.__new__(EditorToolsController)
    controller._owner = owner

    controller.reverse(None, None)

    owner._push_undo.assert_called_once_with()
    assert [page.position for page in document.pages] == [2, 1, 0]
    assert document.pages[1].deleted is True
    assert document.modified is True


def test_page_drop_inside_selected_block_does_not_record_snapshot() -> None:
    document = PDFDocument(path="source.pdf", total_pages=4)
    grid = PageGrid.__new__(PageGrid)
    grid._document = document
    grid._selected_indices = {1, 2}
    grid.on_before_mutate = MagicMock()

    changed = grid._move_selected_pages(3)

    assert changed is False
    grid.on_before_mutate.assert_not_called()
    assert [page.page_number for page in document.pages] == [1, 2, 3, 4]


def test_invalid_single_page_drop_does_not_record_snapshot() -> None:
    document = PDFDocument(path="source.pdf", total_pages=2)
    grid = PageGrid.__new__(PageGrid)
    grid._document = document
    grid.on_before_mutate = MagicMock()

    changed = grid._move_single_page(-1, 0)

    assert changed is False
    grid.on_before_mutate.assert_not_called()


def test_thumbnail_ocr_notification_skips_unchanged_state() -> None:
    thumbnail = PageThumbnail.__new__(PageThumbnail)
    thumbnail._page_state = PageState(page_number=1)
    thumbnail.on_before_mutate = MagicMock()
    thumbnail.emit = MagicMock()
    thumbnail._update_appearance = MagicMock()
    check = MagicMock()
    check.get_active.return_value = True

    thumbnail._on_ocr_toggled(check)

    thumbnail.on_before_mutate.assert_not_called()
    thumbnail.emit.assert_not_called()


def test_delete_shortcut_delegates_single_snapshot_to_grid() -> None:
    document = PDFDocument(path="source.pdf", total_pages=1)
    owner = _owner(document, selected={0})
    owner._page_grid.toggle_ocr_for_selected = MagicMock(side_effect=owner._push_undo)

    handled = EditorPageActionsMixin._on_key_pressed(
        owner,
        MagicMock(),
        Gdk.KEY_Delete,
        0,
        Gdk.ModifierType(0),
    )

    assert handled is True
    owner._push_undo.assert_called_once_with()


def test_compress_save_copies_atomically_then_removes_owned_temp() -> None:
    owner = _owner(PDFDocument(path="source.pdf", total_pages=1))
    owner._show_info = MagicMock()
    controller = EditorToolsController.__new__(EditorToolsController)
    controller._owner = owner
    dialog = MagicMock()
    dialog.save_finish.return_value.get_path.return_value = "/output/compressed.pdf"

    with (
        patch("bigocrpdf.utils.durable_writes.copy_file_atomically") as copy_pdf,
        patch("bigocrpdf.utils.temp_manager.remove_tracked_file") as remove_file,
    ):
        controller._finish_compress_save(dialog, MagicMock(), "/tmp/compressed.pdf", "done")

    copy_pdf.assert_called_once_with(
        "/tmp/compressed.pdf",
        "/output/compressed.pdf",
        overwrite=True,
    )
    remove_file.assert_called_once_with("/tmp/compressed.pdf")
    owner._show_info.assert_called_once_with("done")


def _compress(
    compress_pdf: MagicMock,
    *,
    mapped: bool = True,
    size_after: int = 1,
    response: str = "save",
) -> tuple[Any, MagicMock, MagicMock, MagicMock]:
    """Run the editor's compression with the worker thread inlined, the user
    editing while it runs, and the result dialog answered with ``response``."""
    document = PDFDocument(path="source.pdf", total_pages=2)
    document.pages[0].thumbnail_pixbuf = object()
    pages_at_start = [dataclasses.replace(page, thumbnail_pixbuf=None) for page in document.pages]
    owner = _owner(document)
    owner._display_path = "source.pdf"
    owner._default_save_dir = MagicMock(return_value="/output")
    owner._show_busy = MagicMock()
    owner._end_busy = MagicMock()
    owner.get_mapped = MagicMock(return_value=mapped)
    action = MagicMock()
    owner._actions = {"compress": action}
    controller = EditorToolsController.__new__(EditorToolsController)
    controller._owner = owner
    alert = MagicMock()
    save_dialog = MagicMock()
    sizes = {"/tmp/edited.pdf": 2, "/tmp/compressed.pdf": size_after}

    with (
        patch(
            "bigocrpdf.ui.pdf_editor.page_operations.apply_changes_to_pdf",
            return_value=True,
        ) as apply_changes,
        patch("bigocrpdf.services.pdf_operations.compress_pdf", compress_pdf),
        patch(
            "bigocrpdf.utils.temp_manager.mkstemp",
            side_effect=[
                (10, "/tmp/edited.pdf"),
                (11, "/tmp/compressed.pdf"),
            ],
        ),
        patch("bigocrpdf.ui.pdf_editor.editor_tools_controller.os.close"),
        patch(
            "bigocrpdf.ui.pdf_editor.editor_tools_controller.os.path.getsize",
            side_effect=sizes.__getitem__,
        ),
        patch("bigocrpdf.utils.temp_manager.remove_file") as remove_file,
        patch(
            "bigocrpdf.ui.pdf_editor.editor_tools_controller.Adw.AlertDialog",
            return_value=alert,
        ),
        patch(
            "bigocrpdf.ui.pdf_editor.editor_tools_controller.Gtk.FileDialog",
            return_value=save_dialog,
        ),
        patch("bigocrpdf.ui.pdf_editor.page_thumbnail_export.run_in_worker") as run_in_worker,
    ):

        def edit_while_compressing(work, on_done):
            action.set_enabled.assert_called_with(False)
            # The document is written in the worker, not on the main loop.
            apply_changes.assert_not_called()
            document.pages[0].deleted = True
            document.pages.append(PageState(page_number=3))
            on_done(work())

        run_in_worker.side_effect = edit_while_compressing
        controller._do_compress(60, 150)
        if alert.connect.called:
            alert.connect.call_args.args[1](alert, response)

    action.set_enabled.assert_called_with(True)
    owner._end_busy.assert_called_once()
    snapshot, written = apply_changes.call_args.args
    assert written == "/tmp/edited.pdf"
    assert snapshot is not document
    assert snapshot.pages == pages_at_start
    remove_file.assert_any_call("/tmp/edited.pdf")
    return owner, alert, save_dialog, remove_file


def test_compress_shows_size_before_saving() -> None:
    owner, alert, save_dialog, remove_file = _compress(
        MagicMock(return_value=SimpleNamespace(success=True, message="compressed"))
    )

    assert "→" in alert.set_body.call_args.args[0]
    alert.present.assert_called_once_with(owner)
    save_dialog.save.assert_called_once()
    assert save_dialog.save.call_args.args[0] is owner
    assert call("/tmp/compressed.pdf") not in remove_file.call_args_list


def test_cancelled_compress_removes_its_result() -> None:
    _, _, save_dialog, remove_file = _compress(
        MagicMock(return_value=SimpleNamespace(success=True, message="compressed")),
        response="cancel",
    )

    save_dialog.save.assert_not_called()
    remove_file.assert_any_call("/tmp/compressed.pdf")


def test_unshrunk_compress_offers_no_save() -> None:
    _, alert, save_dialog, remove_file = _compress(
        MagicMock(return_value=SimpleNamespace(success=True, message="compressed")),
        size_after=3,
        response="cancel",
    )

    responses = [args.args[0] for args in alert.add_response.call_args_list]
    assert responses == ["cancel"]
    save_dialog.save.assert_not_called()
    remove_file.assert_any_call("/tmp/compressed.pdf")


def test_compress_crash_is_reported() -> None:
    owner, alert, _, remove_file = _compress(
        MagicMock(side_effect=RuntimeError("1-bit RGB is not supported"))
    )

    alert.present.assert_not_called()
    remove_file.assert_any_call("/tmp/compressed.pdf")
    assert "1-bit RGB" in owner._show_error.call_args.args[0]


def test_closed_editor_gets_no_save_dialog() -> None:
    _, alert, _, remove_file = _compress(
        MagicMock(return_value=SimpleNamespace(success=True, message="compressed")), mapped=False
    )

    alert.present.assert_not_called()
    remove_file.assert_any_call("/tmp/compressed.pdf")


def test_compress_save_failure_removes_owned_temp() -> None:
    owner = _owner(PDFDocument(path="source.pdf", total_pages=1))
    owner._show_error = MagicMock()
    controller = EditorToolsController.__new__(EditorToolsController)
    controller._owner = owner
    dialog = MagicMock()
    dialog.save_finish.return_value.get_path.return_value = "/output/compressed.pdf"

    with (
        patch(
            "bigocrpdf.utils.durable_writes.copy_file_atomically",
            side_effect=OSError("disk full"),
        ),
        patch("bigocrpdf.utils.temp_manager.remove_tracked_file") as remove_file,
    ):
        controller._finish_compress_save(dialog, MagicMock(), "/tmp/compressed.pdf", "done")

    remove_file.assert_called_once_with("/tmp/compressed.pdf")
    owner._show_error.assert_called_once()


def _banner_window() -> Any:
    from bigocrpdf.ui.pdf_editor.editor_window import PDFEditorWindow

    label = SimpleNamespace(text="")
    label.set_text = lambda text: setattr(label, "text", text)
    label.get_text = lambda: label.text
    window = SimpleNamespace(
        _notification_timer_id=None,
        _busy_message=None,
        _notification_icon=MagicMock(),
        _notification_label=label,
        _notification_box=MagicMock(),
        _notification_revealer=MagicMock(),
        announce=MagicMock(),
    )
    for name in (
        "_show_notification",
        "_on_notification_timeout",
        "_hide_notification",
        "_show_info",
        "_show_busy",
        "_end_busy",
    ):
        setattr(window, name, getattr(PDFEditorWindow, name).__get__(window))
    return window


def test_busy_banner_outlasts_other_messages() -> None:
    window = _banner_window()
    timers: list[Any] = []

    with (
        patch("bigocrpdf.ui.pdf_editor.editor_window.set_a11y_label"),
        patch(
            "bigocrpdf.ui.pdf_editor.editor_window.GLib.timeout_add_seconds",
            side_effect=lambda _seconds, callback: timers.append(callback) or len(timers),
        ),
        patch("bigocrpdf.ui.pdf_editor.editor_window.GLib.source_remove") as source_remove,
    ):
        window._show_busy("Compressing")
        window._show_info("Saved")
        timers[-1]()
        assert window._notification_label.text == "Compressing"
        window._notification_revealer.set_reveal_child.assert_called_with(True)

        window._show_info("Saved again")
        window._end_busy()
        assert window._notification_label.text == "Saved again"
        source_remove.assert_not_called()
        timers[-1]()
        window._notification_revealer.set_reveal_child.assert_called_with(False)

        window._show_busy("Compressing")
        window._end_busy()
        window._notification_revealer.set_reveal_child.assert_called_with(False)


@pytest.mark.parametrize("keyval", [Gdk.KEY_Escape, Gdk.KEY_Delete, Gdk.KEY_minus])
def test_an_open_dialog_keeps_its_keys(keyval) -> None:
    """Escape or Delete in a dialog never closes the editor or edits pages behind it."""
    owner = _owner(PDFDocument(path="source.pdf", total_pages=2), selected={0})
    owner.get_visible_dialog = lambda: object()
    owner.close = MagicMock()
    owner._page_grid.toggle_ocr_for_selected = MagicMock()
    owner._zoom_step = MagicMock()

    handled = EditorPageActionsMixin._on_key_pressed(owner, MagicMock(), keyval, 0, 0)

    assert not handled
    owner.close.assert_not_called()
    owner._page_grid.toggle_ocr_for_selected.assert_not_called()
    owner._zoom_step.assert_not_called()


def test_edits_wait_for_running_save() -> None:
    document = PDFDocument(path="source.pdf", total_pages=1)
    owner = _owner(document)
    owner._saving = True
    owner._undo = MagicMock()
    owner._page_grid.select_all = MagicMock()
    owner._paste_from_clipboard = MagicMock()

    assert EditorPageActionsMixin._handle_ctrl_shortcut(owner, Gdk.KEY_z)
    assert EditorPageActionsMixin._add_files_to_document(owner, ["added.pdf"]) is False

    owner._undo.assert_not_called()
    assert document.total_pages == 1


def test_help_lists_every_ctrl_shortcut() -> None:
    content = Gtk.Box()
    EditorHelpController._append_help_shortcuts(content)
    listed = set()
    row = content.get_last_child().get_first_child()
    while row is not None:
        for key in row.get_first_child().get_label().split(" / "):
            if key.startswith("Ctrl+"):
                name = key.removeprefix("Ctrl+")
                listed.add(Gdk.keyval_from_name(name.lower() if len(name) == 1 else name))
        row = row.get_next_sibling()

    owner = cast(Any, MagicMock(_saving=True))
    candidates = [Gdk.keyval_from_name(chr(c)) for c in range(ord("a"), ord("z") + 1)]
    candidates += [Gdk.KEY_Up, Gdk.KEY_Down, Gdk.KEY_Left, Gdk.KEY_Right]
    handled = {
        key for key in candidates if EditorPageActionsMixin._handle_ctrl_shortcut(owner, key)
    }

    assert listed == handled


def test_sidebar_rows_offer_activate_action() -> None:
    Adw.init()
    reversed_pages = MagicMock()
    selected = MagicMock()
    editor = Gio.SimpleActionGroup()
    reverse = Gio.SimpleAction.new("reverse", None)
    reverse.connect("activate", lambda *_: reversed_pages())
    editor.add_action(reverse)
    sidebar = Gtk.Box()
    sidebar.insert_action_group("editor", editor)
    layout = cast(Any, None)
    action_row = EditorWindowLayoutMixin._document_action_row(
        layout, "Reverse", "icon", "editor.reverse"
    )
    signal_row = EditorWindowLayoutMixin._page_action_row(layout, "Select", "icon", selected)
    sidebar.append(action_row)
    sidebar.append(signal_row)

    assert action_row.activate_action("row.activate", None)
    assert signal_row.activate_action("row.activate", None)
    reversed_pages.assert_called_once_with()
    selected.assert_called_once_with(signal_row)


def test_include_all_row_claims_no_shortcut() -> None:
    Adw.init()

    class Sidebar(EditorWindowLayoutMixin):
        _on_include_all = MagicMock()

    sidebar = Sidebar()
    group = sidebar._create_page_actions_group()
    rows = []
    stack = [group]
    while stack:
        child = stack.pop()
        if isinstance(child, Adw.ActionRow):
            rows.append(child)
        widget = child.get_first_child()
        while widget is not None:
            stack.append(widget)
            widget = widget.get_next_sibling()
    include_all = next(row for row in rows if "Include" in row.get_title())

    include_all.activate_action("row.activate", None)

    # No shortcut includes every page: Ctrl+A selects them instead.
    assert "Ctrl+" not in include_all.get_tooltip_text()
    Sidebar._on_include_all.assert_called_once()


def test_split_of_an_unreadable_image_page_reports_it_and_leaves_no_file(tmp_path) -> None:
    from bigocrpdf.utils import temp_manager

    garbage = tmp_path / "garbage.png"
    garbage.write_bytes(b"not an image")
    document = PDFDocument(
        path=str(tmp_path / "source.pdf"),
        pages=[PageState(page_number=1, position=0, source_file=str(garbage))],
    )
    owner = _owner(document)
    owner._actions = {"split-pages": MagicMock(), "split-size": MagicMock()}
    owner._show_busy = MagicMock()
    owner._end_busy = MagicMock()
    owner._show_info = MagicMock()
    controller = EditorToolsController.__new__(EditorToolsController)
    controller._owner = owner
    dialog = MagicMock()
    dialog.select_folder_finish.return_value.get_path.return_value = str(tmp_path / "parts")
    created: list[str] = []
    make_temp = temp_manager.mkstemp

    def tracked_temp(**options: str) -> tuple[int, str]:
        fd, path = make_temp(**options)
        created.append(path)
        return fd, path

    with (
        patch(
            "bigocrpdf.ui.pdf_editor.page_thumbnail_export.run_in_worker",
            side_effect=lambda work, deliver: deliver(work()),
        ),
        patch("bigocrpdf.utils.temp_manager.mkstemp", side_effect=tracked_temp),
    ):
        controller._finish_split(dialog, MagicMock(), "pages", 1)

    owner._show_error.assert_called_once_with("Failed to prepare document for splitting.")
    owner._end_busy.assert_called_once_with()
    owner._actions["split-pages"].set_enabled.assert_called_with(True)
    assert created
    assert not any(os.path.exists(path) for path in created)


def _editor_made_from_image(tmp_path) -> Any:
    """An editor whose document is the temporary PDF the image photo1.png became."""
    owner = _owner(PDFDocument(path=str(tmp_path / "bigocr_img_x1y2.pdf"), total_pages=1))
    owner._display_path = str(tmp_path / "photo1.png")
    owner._default_save_dir = lambda: str(tmp_path)
    return owner


def test_compress_offers_a_pdf_named_after_the_image(tmp_path) -> None:
    controller = EditorToolsController.__new__(EditorToolsController)
    controller._owner = _editor_made_from_image(tmp_path)

    with patch("bigocrpdf.ui.pdf_editor.editor_tools_controller.Gtk.FileDialog") as file_dialog:
        controller._choose_compressed_destination(str(tmp_path / "compressed.pdf"), "")

    file_dialog.return_value.set_initial_name.assert_called_once_with("compressed_photo1.pdf")


def test_split_parts_are_named_after_the_image(tmp_path) -> None:
    owner = _editor_made_from_image(tmp_path)
    owner._actions = {"split-pages": MagicMock(), "split-size": MagicMock()}
    owner._show_busy = MagicMock()
    owner._end_busy = MagicMock()
    owner._show_info = MagicMock()
    controller = EditorToolsController.__new__(EditorToolsController)
    controller._owner = owner
    dialog = MagicMock()
    dialog.select_folder_finish.return_value.get_path.return_value = str(tmp_path)

    with (
        patch(
            "bigocrpdf.ui.pdf_editor.page_thumbnail_export.run_in_worker",
            side_effect=lambda work, deliver: deliver(work()),
        ),
        patch("bigocrpdf.ui.pdf_editor.page_operations.apply_changes_to_pdf", return_value=True),
        patch("bigocrpdf.services.pdf_operations.split_by_pages") as split_by_pages,
    ):
        controller._finish_split(dialog, MagicMock(), "pages", 1)

    assert split_by_pages.call_args.kwargs["prefix"] == "photo1"


def test_files_read_during_a_quit_close_the_editor() -> None:
    """A split ended while files were still read: the read's end carries out the quit."""
    owner = _owner(PDFDocument(path="source.pdf", total_pages=1))
    owner._close_when_written = MagicMock()

    EditorPageActionsMixin._add_counted_pages(owner, owner._document, [], "pasted", None)

    owner._close_when_written.assert_called_once_with()


@pytest.mark.parametrize("closing", ["_quit_when_written", "_close_prepared"])
def test_a_closing_editor_takes_no_shortcut_edits(closing) -> None:
    owner = _owner(PDFDocument(path="source.pdf", total_pages=2), selected={0})
    setattr(owner, closing, True)
    owner._page_grid.toggle_ocr_for_selected = MagicMock()
    owner._page_grid.select_all = MagicMock()
    owner._paste_from_clipboard = MagicMock()
    owner._undo = MagicMock()

    EditorPageActionsMixin._on_key_pressed(owner, MagicMock(), Gdk.KEY_Delete, 0, 0)
    EditorPageActionsMixin._on_key_pressed(
        owner, MagicMock(), Gdk.KEY_z, 0, Gdk.ModifierType.CONTROL_MASK
    )

    owner._page_grid.toggle_ocr_for_selected.assert_not_called()
    owner._undo.assert_not_called()


def test_editor_banners_are_announced_once() -> None:
    """Saved, refused paste and split notices reach a screen reader; the busy
    banner coming back after one is not announced again."""
    from bigocrpdf.ui.pdf_editor.editor_window import PDFEditorWindow

    editor: Any = SimpleNamespace(
        _notification_timer_id=None,
        _notification_icon=MagicMock(),
        _notification_label=MagicMock(),
        _notification_box=Gtk.Box(),
        _notification_revealer=MagicMock(),
        _busy_message="Saving…",
        announce=MagicMock(),
    )
    editor._show_notification = lambda *args, **kwargs: PDFEditorWindow._show_notification(
        editor, *args, **kwargs
    )

    PDFEditorWindow._show_info(editor, "Saved: a.pdf", timeout=0)
    PDFEditorWindow._hide_notification(editor)

    assert [entry.args[0] for entry in editor.announce.call_args_list] == ["Saved: a.pdf"]


def test_unreadable_added_image_is_named_plainly() -> None:
    from bigocrpdf.utils.image_pages import UnreadableImageError

    owner = _owner(PDFDocument(path="source.pdf", total_pages=1))
    error = UnreadableImageError("/x/broken.png: 'cannot identify image file <_io.BytesIO>'")

    EditorPageActionsMixin._add_counted_pages(
        owner, owner._document, [("/x/broken.png", error)], "added", None
    )

    owner._show_error.assert_called_once_with("Could not read the image broken.png")
