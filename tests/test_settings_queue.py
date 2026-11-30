"""Queue UI behavior and persistence contracts."""

import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import gi
import pytest

gi.require_version("Gdk", "4.0")
gi.require_version("Gio", "2.0")
from gi.repository import Gdk, Gio, GObject, Gtk

from bigocrpdf.ui.dialogs_manager import DialogsManager
from bigocrpdf.ui.settings_queue_mixin import SettingsQueueMixin


def _manager(settings) -> Any:
    manager: Any = SettingsQueueMixin.__new__(SettingsQueueMixin)
    manager.window = SimpleNamespace(
        settings=settings,
        ui=SimpleNamespace(
            custom_header_bar=MagicMock(), show_toast=MagicMock(), update_file_info=MagicMock()
        ),
        announce_status=MagicMock(),
    )
    manager.refresh_queue_status = MagicMock()
    return manager


def test_reorder_refreshes_only_after_persisted_move() -> None:
    settings = SimpleNamespace(_move_file=MagicMock(return_value=False))
    manager = _manager(settings)
    manager._populate_file_list = MagicMock()

    assert manager._on_reorder_drop(0, 1) is False
    manager._populate_file_list.assert_not_called()

    settings._move_file.return_value = True

    assert manager._on_reorder_drop(0, 1) is True
    manager._populate_file_list.assert_called_once_with()


def test_failed_remove_does_not_announce_success() -> None:
    settings = SimpleNamespace(
        selected_files=["/tmp/input.pdf"],
        _remove_file=MagicMock(return_value=False),
    )
    manager = _manager(settings)

    manager._remove_single_file(0)

    manager.refresh_queue_status.assert_not_called()
    manager.window.announce_status.assert_not_called()


def test_drop_uses_gdk_file_list_and_ignores_remote_files(tmp_path: Path) -> None:
    local_pdf = tmp_path / "local.pdf"
    local_pdf.write_bytes(b"%PDF-1.4\n")
    files = Gdk.FileList.new_from_array(
        [
            Gio.File.new_for_uri("https://example.com/remote.pdf"),
            Gio.File.new_for_path(str(local_pdf)),
        ]
    )
    settings = SimpleNamespace(
        selected_files=[],
        original_file_paths={},
        add_files=MagicMock(return_value=1),
    )
    manager = _manager(settings)
    manager.window.ui.dialogs_manager = DialogsManager(
        MagicMock(),
        settings,
        manager.window.ui.show_toast,
        is_queue_page=lambda: True,
        show_converting=MagicMock(),
    )

    assert manager._on_drop(MagicMock(), files, 0, 0) is True

    settings.add_files.assert_called_once_with([str(local_pdf)])
    # update_file_info announces the queue count to screen readers and repaints.
    manager.window.ui.update_file_info.assert_called_once_with()


def test_unreadable_dropped_image_is_reported(tmp_path: Path, finish_image_conversions) -> None:
    garbage = tmp_path / "garbage.png"
    garbage.write_bytes(b"not an image")
    settings = SimpleNamespace(
        selected_files=[], original_file_paths={}, _add_generated_file=MagicMock()
    )
    manager = _manager(settings)
    show_toast = manager.window.ui.show_toast
    manager.window.ui.dialogs_manager = DialogsManager(
        MagicMock(), settings, show_toast, is_queue_page=lambda: True, show_converting=MagicMock()
    )

    files = Gdk.FileList.new_from_array([Gio.File.new_for_path(str(garbage))])
    assert manager._on_drop(MagicMock(), files, 0, 0) is True
    finish_image_conversions()

    assert show_toast.call_count == 1
    assert "garbage.png" in show_toast.call_args.args[0]
    settings._add_generated_file.assert_not_called()


def test_drop_rejects_values_outside_declared_target_type() -> None:
    settings = SimpleNamespace(selected_files=[], original_file_paths={})
    manager = _manager(settings)

    assert manager._on_drop(MagicMock(), Gio.File.new_for_path("/tmp/file.pdf"), 0, 0) is False
    manager.refresh_queue_status.assert_not_called()


@pytest.mark.parametrize("origin", ["selected", "pasted", "dropped"])
def test_queued_image_not_queued_again(tmp_path: Path, origin: str) -> None:
    image = tmp_path / "scan.png"
    image.write_bytes(b"png")
    settings = SimpleNamespace(
        selected_files=["/tmp/bigocr_images_1.pdf"],
        original_file_paths={"/tmp/bigocr_images_1.pdf": str(image)},
        generated_sources={},
        add_files=MagicMock(),
    )
    show_toast = MagicMock()
    manager = DialogsManager(
        MagicMock(), settings, show_toast, is_queue_page=lambda: True, show_converting=MagicMock()
    )
    manager.queue_images_as_pdfs = MagicMock()
    on_done, on_nothing_new = MagicMock(), MagicMock()

    assert manager.queue_files([str(image)], origin, on_done, on_nothing_new) is False

    show_toast.assert_called_once_with("Already in the queue: scan.png")
    manager.queue_images_as_pdfs.assert_not_called()
    settings.add_files.assert_not_called()
    on_done.assert_not_called()
    on_nothing_new.assert_not_called()


def test_queue_split_refuses_duplicates_aliases_and_non_regular_files(tmp_path: Path) -> None:
    queued = tmp_path / "queued.pdf"
    queued.write_bytes(b"%PDF-1.4\n")
    queued_alias = tmp_path / "queued-alias.pdf"
    queued_alias.symlink_to(queued)
    original_image = tmp_path / "source.png"
    original_image.write_bytes(b"png")
    new_pdf = tmp_path / "new.pdf"
    new_pdf.write_bytes(b"%PDF-1.4\n")
    directory = tmp_path / "folder.pdf"
    directory.mkdir()

    settings = SimpleNamespace(
        selected_files=[str(queued)],
        original_file_paths={"/tmp/generated.pdf": str(original_image)},
        generated_sources={},
    )
    manager = DialogsManager(
        MagicMock(), settings, MagicMock(), is_queue_page=lambda: True, show_converting=MagicMock()
    )

    assert manager._split_queued_files(
        [
            str(queued_alias),
            str(original_image),
            str(directory),
            str(new_pdf),
            str(new_pdf),
        ]
    ) == ([str(new_pdf)], [str(queued_alias), str(original_image), str(new_pdf)])


def test_list_refresh_does_not_render_hidden_grid() -> None:
    settings = SimpleNamespace(selected_files=[])
    manager = _manager(settings)
    manager.file_list_box = MagicMock()
    manager.file_list_box.get_first_child.return_value = None
    manager.placeholder = MagicMock()
    manager._item_popover = None
    manager._queue_view_stack = MagicMock()
    manager._queue_view_stack.get_visible_child_name.return_value = "list"
    manager._populate_grid = MagicMock()

    manager._populate_file_list()

    manager._populate_grid.assert_not_called()


def test_cleanup_cancels_queue_workers_and_callbacks() -> None:
    manager = _manager(SimpleNamespace())
    manager._queue_metadata_closed = False
    manager._queue_metadata_waiters = {"/tmp/input.pdf": [MagicMock()]}
    pool = MagicMock()
    manager._queue_metadata_pool = pool
    manager._item_popover = None

    manager.cleanup()

    assert manager._queue_metadata_closed is True
    assert manager._queue_metadata_waiters == {}
    assert manager._queue_metadata_pool is None
    pool.shutdown.assert_called_once_with(
        wait=False,
        cancel_futures=True,
    )


def _ccitt_g4_strip(width: int, height: int) -> bytes:
    """Group 4 data of a striped 1-bit image, as a PDF CCITT image holds it."""
    import io

    from PIL import Image, TiffImagePlugin

    image = Image.new("1", (width, height), 1)
    for x in range(0, width, 7):
        for y in range(height):
            image.putpixel((x, y), 0)
    buffer = io.BytesIO()
    TiffImagePlugin.WRITE_LIBTIFF = True
    image.save(buffer, "TIFF", compression="group4")
    tiff = Image.open(io.BytesIO(buffer.getvalue()))
    offset, count = tiff.tag_v2[273][0], tiff.tag_v2[279][0]
    return buffer.getvalue()[offset : offset + count]


@pytest.mark.skipif(shutil.which("pdfimages") is None, reason="no pdfimages")
def test_extract_image_saves_each_ccitt_image_as_png(tmp_path: Path) -> None:
    import pikepdf
    from PIL import Image

    from bigocrpdf.ui.settings_queue_mixin import _pdf_image_metadata

    pdf = pikepdf.new()
    page = pdf.add_blank_page(page_size=(300, 300))
    images = pikepdf.Dictionary()
    content = []
    for index, width in enumerate((64, 48)):
        stream = pikepdf.Stream(pdf, _ccitt_g4_strip(width, 32))
        stream.Type = pikepdf.Name.XObject
        stream.Subtype = pikepdf.Name.Image
        stream.Width, stream.Height = width, 32
        stream.ColorSpace = pikepdf.Name.DeviceGray
        stream.BitsPerComponent = 1
        stream.Filter = pikepdf.Name.CCITTFaxDecode
        stream.DecodeParms = pikepdf.Dictionary(K=-1, Columns=width, Rows=32)
        images[f"/Im{index}"] = stream
        content.append(f"q {width} 0 0 32 10 {10 + index * 50} cm /Im{index} Do Q")
    page.Resources = pikepdf.Dictionary(XObject=images)
    page.Contents = pikepdf.Stream(pdf, "\n".join(content).encode())
    source = tmp_path / "fax.pdf"
    pdf.save(source)
    _count, _formats, details = _pdf_image_metadata(str(source))

    for index, img_info in enumerate(details):
        target = tmp_path / f"image{index}.png"
        assert SettingsQueueMixin._publish_extracted_image(str(source), img_info, str(target))
        with Image.open(target) as saved:
            assert (saved.format, saved.size) == ("PNG", ((64, 48)[index], 32))


def test_merged_images_count_as_queued(tmp_path: Path) -> None:
    images = [tmp_path / f"page{number}.png" for number in (1, 2, 3)]
    for image in images:
        image.write_bytes(b"png")
    merged, removed = "/tmp/bigocr_images_merged.pdf", "/tmp/bigocr_images_removed.pdf"
    settings = SimpleNamespace(
        selected_files=[merged],
        original_file_paths={merged: str(images[0])},
        generated_sources={
            merged: (str(images[0]), str(images[1])),
            removed: (str(images[2]),),
        },
    )
    manager = DialogsManager(
        MagicMock(), settings, MagicMock(), is_queue_page=lambda: True, show_converting=MagicMock()
    )

    new_files, already_queued = manager._split_queued_files([str(image) for image in images])

    assert already_queued == [str(images[0]), str(images[1])]
    assert new_files == [str(images[2])]


@pytest.mark.skipif(shutil.which("pdfimages") is None, reason="pdfimages is not installed")
def test_inline_image_size_is_its_size(tmp_path: Path) -> None:
    import pikepdf

    from bigocrpdf.ui.settings_queue_mixin import _pdf_image_metadata

    pdf_path = tmp_path / "images.pdf"
    red = b"\xff\x00\x00" * 2
    with pikepdf.Pdf.new() as pdf:
        pdf.add_blank_page()
        page = pdf.pages[0]
        page.Resources = pikepdf.Dictionary(
            XObject=pikepdf.Dictionary(
                Im0=pdf.make_stream(
                    red,
                    Type=pikepdf.Name.XObject,
                    Subtype=pikepdf.Name.Image,
                    Width=2,
                    Height=1,
                    ColorSpace=pikepdf.Name.DeviceRGB,
                    BitsPerComponent=8,
                )
            )
        )
        inline = b"BI /W 2 /H 1 /CS /RGB /BPC 8 ID " + red + b" EI"
        page.Contents = pdf.make_stream(
            b"q 40 0 0 20 100 100 cm " + inline + b" Q q 40 0 0 20 200 200 cm /Im0 Do Q"
        )
        pdf.save(pdf_path)

    _count, _formats, details = _pdf_image_metadata(str(pdf_path))

    # pdfimages -list prints the size in bytes with a B and the ratio with a %.
    assert [detail["size"][-1] for detail in details] == ["B", "B"]


def test_reorder_target_refuses_text() -> None:
    manager = _manager(SimpleNamespace())
    item = Gtk.Box()

    manager._attach_queue_item_controllers(item, 0)

    [drop] = [
        controller
        for controller in item.observe_controllers()
        if isinstance(controller, Gtk.DropTarget)
    ]
    # The formats a drop from another program can be read into.
    readable = drop.get_formats().union_deserialize_mime_types()
    assert not readable.contain_mime_type("text/plain;charset=utf-8")
    assert drop.get_formats().contain_gtype(GObject.TYPE_INT)
