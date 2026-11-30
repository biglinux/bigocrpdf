"""The settings banner tells the person when their settings are only in memory."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")

from gi.repository import Adw

from bigocrpdf.ui.window_ui import BigOcrPdfUI


def test_banner_follows_last_save():
    banner = Adw.Banner(use_markup=False)
    settings = SimpleNamespace(save_error="Permission denied: <settings.json>")
    page = SimpleNamespace(sync_ui_to_settings=MagicMock())
    ui = SimpleNamespace(
        settings_banner=banner,
        settings_page_manager=page,
        window=SimpleNamespace(settings=settings),
    )

    BigOcrPdfUI.report_settings_saved(ui, False)

    assert banner.get_revealed()
    # The cause is shown as written, markup characters included.
    assert "Permission denied: <settings.json>" in banner.get_title()

    BigOcrPdfUI.report_settings_saved(ui, True)

    assert not banner.get_revealed()
    # The save that reached the file may have loaded settings the page does not show yet.
    page.sync_ui_to_settings.assert_called_once_with()

    BigOcrPdfUI.report_settings_saved(ui, True)

    page.sync_ui_to_settings.assert_called_once_with()
