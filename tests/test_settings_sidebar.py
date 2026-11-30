"""Settings sidebar behavior contracts."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import gi
import pytest

gi.require_version("Gtk", "4.0")
from gi.repository import Gtk

from bigocrpdf.ui.settings_sidebar_mixin import SettingsSidebarMixin, image_quality_label


def test_invalid_image_quality_selection_is_ignored() -> None:
    settings = SimpleNamespace(
        image_export_format="original",
        image_export_quality=95,
        force_bilevel_compression=False,
        _save_all_settings=MagicMock(),
    )
    manager = SettingsSidebarMixin.__new__(SettingsSidebarMixin)
    manager.window = SimpleNamespace(settings=settings)
    combo = MagicMock()
    combo.get_selected.return_value = Gtk.INVALID_LIST_POSITION

    manager._on_image_quality_changed(combo, None)

    assert settings.image_export_format == "original"
    assert settings.image_export_quality == 95
    assert settings.force_bilevel_compression is False
    settings._save_all_settings.assert_not_called()


@pytest.mark.parametrize(
    ("image_format", "quality", "bilevel", "label"),
    [
        ("original", 85, False, "Keep Original"),
        ("original", 85, True, "Black & White"),
        ("jpeg", 85, True, "Black & White"),
        ("png", 85, False, "High (85%)"),
        ("jpeg", 30, False, "Very Low (30%)"),
    ],
)
def test_image_quality_label_names_the_choice(image_format, quality, bilevel, label) -> None:
    """The processing summary names what the Image Quality selector shows."""
    settings = SimpleNamespace(
        image_export_format=image_format,
        image_export_quality=quality,
        force_bilevel_compression=bilevel,
    )

    assert image_quality_label(settings) == label


def test_output_summary_names_size_limit_and_layout() -> None:
    manager = SettingsSidebarMixin.__new__(SettingsSidebarMixin)
    manager.window = SimpleNamespace(settings=None)
    manager._create_output_widgets()
    manager._out_row = MagicMock()
    manager.max_size_combo.set_selected(2)
    manager.page_layout_combo.set_selected(3)
    manager.pdfa_switch_row.set_active(True)

    manager._update_output_subtitle()

    manager._out_row.set_subtitle.assert_called_with("Keep Original, PDF/A, 10 MB, Two pages")
