"""No GTK or libadwaita API newer than the supported floor may be used.

Checking class names is not enough: Adw.ViewStack has existed since 1.0 but only
learned set_enable_transitions() in 1.7. This walks the GObject introspection
data, which records the version every class, function, constructor, method,
property and enumeration member was introduced in.
"""

import ast
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

import bigocrpdf

NS = "{http://www.gtk.org/introspection/core/1.0}"
GIR_DIRS = (Path("/usr/share/gir-1.0"), Path("/usr/share/gir-1.0/gir-1.0"))

SRC_ROOT = Path(bigocrpdf.__file__).parent

GIR_FILES = {"Adw": "Adw-1.gir", "Gtk": "Gtk-4.0.gir", "Gly": "Gly-2.gir"}
# glycin is no runtime check of its own: the package requires the version.
FLOORS = {"Adw": bigocrpdf._MIN_ADW_VERSION, "Gtk": bigocrpdf._MIN_GTK_VERSION, "Gly": (2, 1)}

TYPE_TAGS = {f"{NS}{tag}" for tag in ("class", "interface", "record", "enumeration", "bitfield")}
TOP_LEVEL_TAGS = TYPE_TAGS | {f"{NS}{tag}" for tag in ("function", "constant", "callback")}
MEMBER_TAGS = {f"{NS}{tag}" for tag in ("method", "property", "constructor", "function", "member")}


def _gir_path(filename: str) -> Path | None:
    for directory in GIR_DIRS:
        candidate = directory / filename
        if candidate.is_file():
            return candidate
    return None


def _above(version: str | None, floor: tuple[int, int]) -> bool:
    if not version:
        return False
    try:
        parsed = tuple(int(part) for part in version.split(".")[:2])
    except ValueError:
        return False
    return parsed > floor


def _python_name(member: ET.Element) -> str:
    """The spelling PyGObject gives a member: property keywords use
    underscores, enumeration members are upper case."""
    name = member.get("name", "").replace("-", "_")
    return name.upper() if member.tag == f"{NS}member" else name


class Introspection:
    """What each namespace introduced after its floor, and the type hierarchy."""

    def __init__(self, floors: dict[str, tuple[int, int]]) -> None:
        self.types: set[str] = set()
        self.new_symbols: set[str] = set()
        self.new_members: dict[str, set[str]] = {}
        self.parents: dict[str, str] = {}
        for namespace, floor in floors.items():
            gir = _gir_path(GIR_FILES[namespace])
            if gir is None:
                pytest.skip(f"{GIR_FILES[namespace]} not installed; introspection data unavailable")
            root = ET.parse(gir).getroot().find(f"{NS}namespace")
            assert root is not None, f"{gir} holds no namespace"
            for node in root:
                if node.tag not in TOP_LEVEL_TAGS or not node.get("name"):
                    continue
                qualified = f"{namespace}.{node.get('name')}"
                if _above(node.get("version"), floor):
                    self.new_symbols.add(qualified)
                if node.tag not in TYPE_TAGS:
                    continue
                self.types.add(qualified)
                parent = node.get("parent")
                if parent:
                    self.parents[qualified] = parent if "." in parent else f"{namespace}.{parent}"
                self.new_members[qualified] = {
                    _python_name(member)
                    for member in node
                    if member.tag in MEMBER_TAGS and _above(member.get("version"), floor)
                }

    def new_member(self, type_name: str, attribute: str) -> str | None:
        """The type that introduced ``attribute`` after its floor, walking up
        the hierarchy, or None when it is old enough or unknown."""
        current: str | None = type_name
        while current is not None:
            if attribute in self.new_members.get(current, ()):
                return current
            current = self.parents.get(current)
        return None


def _qualified(node: ast.expr) -> str | None:
    """``Adw.ViewStack`` for an expression spelled that way, else None."""
    if (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id in GIR_FILES
    ):
        return f"{node.value.id}.{node.attr}"
    return None


def _receiver_name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "self"
    ):
        return f"self.{node.attr}"
    return None


def _attribute_receivers(tree: ast.AST) -> dict[str, str]:
    """Map ``self.foo`` / ``foo`` to the type it was constructed from.

    Only direct constructions are tracked (``self.stack = Adw.ViewStack()``),
    which is how every widget in this codebase is built.
    """
    receivers: dict[str, str] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Call):
            continue
        type_name = _qualified(node.value.func)
        if type_name is None:
            continue
        for target in node.targets:
            receiver = _receiver_name(target)
            if receiver is not None:
                receivers[receiver] = type_name
    return receivers


def _offenders(tree: ast.AST, gir: Introspection) -> list[tuple[int, str]]:
    receivers = _attribute_receivers(tree)
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            symbol = _qualified(node)
            if symbol in gir.new_symbols:
                found.append((node.lineno, symbol))
            type_name = _qualified(node.value)
            if type_name not in gir.types:
                receiver = _receiver_name(node.value)
                type_name = receivers.get(receiver) if receiver else None
            owner = gir.new_member(type_name, node.attr) if type_name else None
            if owner is not None:
                found.append((node.lineno, f"{owner}.{node.attr}"))
        elif isinstance(node, ast.Call):
            type_name = _qualified(node.func)
            if type_name not in gir.types:
                continue
            for keyword in node.keywords:
                owner = gir.new_member(type_name, keyword.arg) if keyword.arg else None
                if owner is not None:
                    found.append((node.lineno, f"{owner}.{keyword.arg}"))
    return found


def test_no_api_newer_than_the_floor():
    gir = Introspection(FLOORS)
    offenders = [
        f"{path.relative_to(SRC_ROOT)}:{line} {symbol}"
        for path in sorted(SRC_ROOT.rglob("*.py"))
        for line, symbol in _offenders(ast.parse(path.read_text(encoding="utf-8")), gir)
    ]

    floors = ", ".join(f"{ns} {major}.{minor}" for ns, (major, minor) in FLOORS.items())
    assert not offenders, (
        f"These symbols were introduced after the supported floor ({floors}):\n  "
        + "\n  ".join(offenders)
    )


@pytest.fixture(scope="module")
def old_floor() -> Introspection:
    return Introspection({"Adw": (1, 5), "Gtk": (4, 14)})


# Against a libadwaita 1.5 and GTK 4.14 floor. Each version is the one the gir
# file records for the symbol.
@pytest.mark.parametrize(
    ("source", "expected"),
    [
        # Method on an old class (ViewStack 1.0, set_enable_transitions 1.7).
        (
            "self.stack = Adw.ViewStack()\nself.stack.set_enable_transitions(True)",
            {"Adw.ViewStack.set_enable_transitions"},
        ),
        # Property keyword on an old class (enable-transitions 1.7).
        ("Adw.ViewStack(enable_transitions=True)", {"Adw.ViewStack.enable_transitions"}),
        # New class (Spinner 1.6), and its constructor (ShortcutsItem 1.8).
        ("Adw.Spinner()", {"Adw.Spinner"}),
        (
            "Adw.ShortcutsItem.new('Quit', '<Control>q')",
            {"Adw.ShortcutsItem", "Adw.ShortcutsItem.new"},
        ),
        # Inherited across namespaces (Gtk.Widget limit-events 4.18).
        (
            "dialog = Adw.AlertDialog()\ndialog.set_limit_events(True)",
            {"Gtk.Widget.set_limit_events"},
        ),
        ("Adw.AlertDialog(limit_events=True)", {"Gtk.Widget.limit_events"}),
        # Enumeration member (AccessibleProperty help-text 4.16).
        ("Gtk.AccessibleProperty.HELP_TEXT", {"Gtk.AccessibleProperty.HELP_TEXT"}),
        # Old enough: AlertDialog is 1.5, the rest predate both floors.
        ("dialog = Adw.AlertDialog(heading='x')\ndialog.present(None)", set()),
        ("stack = Adw.ViewStack()\nstack.add_titled(Gtk.Box(), 'a', 'A')", set()),
        ("Adw.Toast(title='x', timeout=3)", set()),
        ("Gtk.AccessibleRole.BUTTON", set()),
        ("box = Gtk.Box(spacing=6)\nbox.append(Gtk.Label(label='x'))", set()),
    ],
)
def test_scanner_reports_symbols_above_floor(old_floor, source, expected):
    """Guard the guard: each kind of symbol is reported, old ones are not."""
    found = {symbol for _line, symbol in _offenders(ast.parse(source), old_floor)}
    assert found == expected
