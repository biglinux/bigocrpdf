"""Durability regressions for small UI preference files."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from bigocrpdf.ui.pdf_editor.editor_help_controller import EditorHelpController
from bigocrpdf.ui.welcome_dialog_controller import WelcomeDialogController


@pytest.mark.parametrize("controller_type", [WelcomeDialogController, EditorHelpController])
def test_symlinked_preference_is_read_and_saved_through_the_link(
    tmp_path: Path, controller_type: type[WelcomeDialogController | EditorHelpController]
) -> None:
    target = tmp_path / "dotfile"
    target.write_text("false", encoding="utf-8")
    preference = tmp_path / "preference"
    preference.symlink_to(target)
    controller = controller_type(MagicMock(), preference)

    assert controller.should_show() is False
    controller.set_show(True)

    assert preference.is_symlink()
    assert target.read_text(encoding="utf-8") == "true"


def test_welcome_preference_only_explicit_false_disables_dialog(tmp_path: Path) -> None:
    preference = tmp_path / "welcome"
    controller = WelcomeDialogController(MagicMock(), preference)

    preference.write_text("false", encoding="utf-8")
    assert controller.should_show() is False

    preference.write_text("invalid", encoding="utf-8")
    assert controller.should_show() is True


def test_invalid_welcome_preference_encoding_defaults_to_visible(tmp_path: Path) -> None:
    preference = tmp_path / "welcome"
    preference.write_bytes(b"\xff")

    assert WelcomeDialogController(MagicMock(), preference).should_show() is True


def test_invalid_editor_help_preference_defaults_to_visible(tmp_path: Path) -> None:
    preference = tmp_path / "editor-help"
    preference.write_text("invalid", encoding="utf-8")

    assert EditorHelpController(MagicMock(), preference).should_show() is True
