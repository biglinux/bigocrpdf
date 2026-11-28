"""Accessibility helpers for GTK4 widgets.

``set_a11y_label`` names a widget for assistive technology;
``offer_activation`` lets it activate a widget GTK exposes no action for.
"""

from __future__ import annotations

from collections.abc import Callable

import gi

gi.require_version("Gtk", "4.0")
from gi.repository import Gio, Gtk


def set_a11y_label(widget: Gtk.Widget, label: str) -> None:
    """Set the accessible label that screen readers (e.g. Orca) announce.

    Args:
        widget: Any GTK4 widget.
        label: Human-readable text for assistive technology.
    """
    widget.update_property([Gtk.AccessibleProperty.LABEL], [label])


def offer_activation(widget: Gtk.Widget, activate: Callable[[], object]) -> None:
    """Give an activatable row a ``row.activate`` action.

    GTK's AT-SPI bridge offers a list row only the actions in its own action
    muxer, so without one assistive technology cannot activate the row.
    """
    action = Gio.SimpleAction.new("activate", None)
    action.connect("activate", lambda *_: activate())
    group = Gio.SimpleActionGroup()
    group.add_action(action)
    widget.insert_action_group("row", group)
