"""The dialog that explains a group of settings: one illustrated card per setting."""

from collections.abc import Mapping

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from gi.repository import Adw, GObject, Gtk

from bigocrpdf.ui.widgets import load_svg_picture
from bigocrpdf.utils.a11y import set_a11y_label


def show_illustrated_settings_dialog(
    parent: Gtk.Widget,
    title: str,
    intro_text: str,
    settings: list[dict],
    widgets: Mapping[str, Gtk.Widget],
) -> None:
    """Present each setting (``key``, ``svg``, ``title``, ``description``) that has a
    widget in *widgets*, with a control bound both ways to that widget."""
    dialog = Adw.Dialog()
    dialog.set_title(title)
    dialog.set_content_width(600)
    dialog.set_content_height(600)

    toolbar = Adw.ToolbarView()
    toolbar.add_top_bar(Adw.HeaderBar())

    scroll = Gtk.ScrolledWindow()
    scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)

    content = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)
    content.set_margin_top(16)
    content.set_margin_bottom(24)
    content.set_margin_start(24)
    content.set_margin_end(24)

    intro = Gtk.Label(label=intro_text)
    intro.set_wrap(True)
    intro.set_xalign(0)
    intro.set_margin_bottom(20)
    intro.add_css_class("dim-label")
    content.append(intro)

    for setting in settings:
        widget = widgets.get(setting["key"])
        if widget:
            content.append(_setting_card(setting, widget))

    scroll.set_child(content)
    toolbar.set_content(scroll)
    dialog.set_child(toolbar)
    dialog.present(parent)


def _setting_card(setting: dict, widget: Gtk.Widget) -> Gtk.Box:
    card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)
    card.add_css_class("card")
    card.set_margin_bottom(12)

    row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=16)
    row.set_margin_top(16)
    row.set_margin_bottom(16)
    row.set_margin_start(16)
    row.set_margin_end(16)

    picture = load_svg_picture(setting["svg"])
    picture.set_valign(Gtk.Align.CENTER)
    row.append(picture)
    row.append(_setting_text(setting))

    control = _setting_control(setting, widget)
    if control is not None:
        row.append(control)

    card.append(row)
    return card


def _setting_text(setting: dict) -> Gtk.Box:
    text_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
    text_box.set_hexpand(True)
    text_box.set_valign(Gtk.Align.CENTER)

    title_label = Gtk.Label(label=setting["title"])
    title_label.add_css_class("heading")
    title_label.set_halign(Gtk.Align.START)
    title_label.set_wrap(True)
    text_box.append(title_label)

    desc = Gtk.Label(label=setting["description"])
    desc.set_wrap(True)
    desc.set_xalign(0)
    desc.add_css_class("dim-label")
    text_box.append(desc)
    return text_box


def _setting_control(setting: dict, widget: Gtk.Widget) -> Gtk.Widget | None:
    """A switch for a switch row, a drop-down for a combo row of strings."""
    if isinstance(widget, Adw.SwitchRow):
        toggle = Gtk.Switch()
        toggle.set_valign(Gtk.Align.CENTER)
        set_a11y_label(toggle, setting["title"])
        widget.bind_property(
            "active",
            toggle,
            "active",
            GObject.BindingFlags.BIDIRECTIONAL | GObject.BindingFlags.SYNC_CREATE,
        )
        return toggle

    if isinstance(widget, Adw.ComboRow):
        source_model = widget.get_model()
        if not isinstance(source_model, Gtk.StringList):
            return None
        items = [source_model.get_string(i) or "" for i in range(source_model.get_n_items())]
        dropdown = Gtk.DropDown(model=Gtk.StringList.new(items))
        dropdown.set_valign(Gtk.Align.CENTER)
        set_a11y_label(dropdown, setting["title"])
        widget.bind_property(
            "selected",
            dropdown,
            "selected",
            GObject.BindingFlags.BIDIRECTIONAL | GObject.BindingFlags.SYNC_CREATE,
        )
        return dropdown

    return None
