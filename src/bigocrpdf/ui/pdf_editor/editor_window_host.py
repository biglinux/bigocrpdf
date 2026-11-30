"""The contract between PDFEditorWindow and the mixins it is built from."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

    from gi.repository import Adw, Gtk

    from bigocrpdf.ui.pdf_editor.page_grid import PageGrid
    from bigocrpdf.ui.pdf_editor.page_model import PDFDocument

    _WindowBase = Adw.Window
else:
    _WindowBase = object


class EditorWindowHost(_WindowBase):
    """The editor window's state and the steps one mixin calls in another.

    To the type checker the mixins are the window itself; at run time this is
    an empty base, and PDFEditorWindow's own bases supply ``Adw.Window``. A
    definition that drifts from its declaration here is a type error.
    """

    if TYPE_CHECKING:
        _document: PDFDocument | None
        _page_grid: PageGrid
        _display_path: str | None
        _pdf_path: str | None
        _saving: bool
        _close_after_save: bool
        _close_prepared: bool
        _standalone: bool

        def _show_error(self, message: str) -> None: ...

        def _run_file_write[T](self, work: Callable[[], T], done: Callable[[T], None]) -> None: ...

        def _close_when_written(self) -> None: ...

        def _editing_locked(self) -> bool: ...

        def _show_notification(
            self, message: str, icon_name: str, timeout: int = 3, *, announce: bool = True
        ) -> None: ...

        def _set_saving(self, saving: bool, message: str | None = None) -> None: ...

        def _push_undo(self) -> None: ...

        def _undo(self) -> None: ...

        def _update_status_bar(self) -> None: ...

        def _zoom_step(self, direction: int) -> None: ...

        def _on_ok_clicked(self, _button: Gtk.Button | None) -> None: ...

        def _on_save_as_clicked(self, _button: Gtk.Button | None) -> None: ...

        def _on_add_files_clicked(self, _button: Gtk.Button) -> None: ...

        def _on_include_all(self) -> None: ...

        def _on_exclude_all(self) -> None: ...

        def _on_page_layout_changed(self, combo: Adw.ComboRow, _pspec) -> None: ...

        def _on_zoom_dropdown_changed(self, dropdown: Gtk.DropDown, _param) -> None: ...

        def _on_selection_changed(self, grid: PageGrid) -> None: ...

        def _on_page_ocr_toggled(self, grid: PageGrid, page_num: int, active: bool) -> None: ...
