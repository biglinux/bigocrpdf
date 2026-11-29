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


def test_full_width_pages_show_the_banner():
    banner = Adw.Banner(use_markup=False)
    retries = []
    ui = SimpleNamespace(
        settings_banner=banner,
        window=SimpleNamespace(),
        _retry_settings_save=lambda _banner: retries.append(True),
    )

    page = BigOcrPdfUI._create_full_width_page_with_header(ui, is_terminal=True)
    banner.set_title("Your settings were not saved")
    banner.set_revealed(True)

    [page_banner] = _banners_in(page)
    assert page_banner.get_revealed()
    assert page_banner.get_title() == "Your settings were not saved"
    page_banner.emit("button-clicked")
    assert retries == [True]


def _banners_in(widget) -> list[Adw.Banner]:
    banners = [widget] if isinstance(widget, Adw.Banner) else []
    child = widget.get_first_child()
    while child is not None:
        banners += _banners_in(child)
        child = child.get_next_sibling()
    return banners
