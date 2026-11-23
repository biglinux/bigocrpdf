"""The widgets and selection state the conclusion page's mixins share."""

from typing import TYPE_CHECKING

import gi

gi.require_version("Gtk", "4.0")
from gi.repository import Gtk

from bigocrpdf.utils.a11y import set_a11y_label
from bigocrpdf.utils.comparison import PDFComparisonResult
from bigocrpdf.utils.i18n import _

if TYPE_CHECKING:
    from bigocrpdf.window import BigOcrPdfWindow

OutputFile = tuple[str, int, int, PDFComparisonResult | None]


def _value_label(text: str, accessible_name: str) -> Gtk.Label:
    label = Gtk.Label(label=text)
    set_a11y_label(label, accessible_name)
    return label


class ConclusionPageState:
    """Result labels, the generated-file list and the bulk selection.

    The page builder places these widgets; the steps one mixin calls in
    another are declared for the type checker alone, so a definition that
    drifts from its declaration is a type error.
    """

    def __init__(self, window: "BigOcrPdfWindow"):
        self.window = window
        self.result_file_count = _value_label("0", _("Files processed"))
        self.result_page_count = _value_label("0", _("Pages processed"))
        self.result_time = _value_label("00:00", _("Processing time"))
        self.result_file_size = _value_label("0 KB", _("Output file size"))
        self.result_size_change = _value_label("--", _("File size change"))
        self.output_list_box = Gtk.ListBox(
            selection_mode=Gtk.SelectionMode.NONE,
            css_classes=["boxed-list", "output-files-list"],
            vexpand=True,
        )
        set_a11y_label(self.output_list_box, _("Output files"))

        self._selection_toggle_btn: Gtk.ToggleButton | None = None
        self._selection_action_bar: Gtk.Box | None = None
        self._selection_count_label: Gtk.Label | None = None
        self._bulk_export_button: Gtk.MenuButton | None = None
        self._selection_mode = False
        self._selected_files: set[str] = set()
        self._output_files: list[OutputFile] = []

    if TYPE_CHECKING:

        def _on_selection_toggle_clicked(self, button: Gtk.ToggleButton) -> None: ...

        def _on_select_all_clicked(self) -> None: ...

        def _on_clear_selection_clicked(self) -> None: ...

        def _refresh_selection_ui(self) -> None: ...

        def _clear_output_list(self) -> None: ...

        def _create_bulk_export_menu_button(self) -> Gtk.MenuButton: ...

        def _open_file(self, file_path: str) -> None: ...

        def _reveal_in_file_manager(self, file_path: str) -> None: ...

        def _show_extracted_text(self, file_path: str) -> None: ...

        def _show_odf_export_options_dialog(self, file_path: str) -> None: ...

        def _show_markdown_export_options_dialog(self, file_path: str) -> None: ...
