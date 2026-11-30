"""Publish OCR PDFs, and read or write structured OCR JSON on request.

An OCR run produces one file: the PDF. Structured OCR data is written only
where the caller asks for it, because a machine-readable copy of the page
text is a second copy of the document, and nobody asked for it to appear
next to their files.

What must outlive the run travels inside the PDF instead. Split outputs
carry their family in a private XMP namespace, which is what lets a later
overwrite retire the parts it replaced without guessing from file names.
"""

from __future__ import annotations

import functools
import hashlib
import hmac
import json
import math
import operator
import os
import re
import stat
import urllib.parse
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from bigocrpdf.services.ocr.config import (
    OcrDocument,
    OcrLayoutBlock,
    OcrLine,
    OcrPage,
    OCRResult,
    OcrWord,
)
from bigocrpdf.utils.durable_writes import (
    fsync_directory,
    fsync_file,
    numbered_path,
    publish_file_atomically,
    publish_file_exclusively,
    regular_file_mode,
    write_text_atomically,
)
from bigocrpdf.utils.logger import logger
from bigocrpdf.utils.pdf_utils import open_pdf

OCR_JSON_VERSION = 2
_LEGACY_JSON_VERSION = 1
_HASH_CHUNK_BYTES = 1024 * 1024

# Private XMP schema for the few facts that must survive inside the PDF.
# XMP is the PDF's own metadata container, so these survive the PDF/A step
# and every tool that preserves metadata; a custom prefix needs its URI
# spelled out, or pikepdf writes an element with no namespace at all.
_XMP_NS = "http://bigocrpdf.biglinux.com.br/ns/ocr/1.0/"
_XMP_PREFIX = "bigocr"
_XMP_FAMILY_ROOT = f"{{{_XMP_NS}}}splitFamilyRoot"
_XMP_PART_INDEX = f"{{{_XMP_NS}}}splitPartIndex"
_XMP_PART_COUNT = f"{{{_XMP_NS}}}splitPartCount"
# What XML 1.0 element text keeps as written: it normalizes a carriage return
# and refuses surrogates, so pikepdf drops them from an undecodable name.
_XML_TEXT_REFUSED = re.compile("[^\t\n\x20-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]")

# PDF/A admits a property outside the predefined schemas only when the XMP
# describes its schema too (ISO 19005-2, 6.6.2.3).
_RDF_NS = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
_PDFA_EXTENSION_NS = "http://www.aiim.org/pdfa/ns/extension/"
_PDFA_SCHEMA_NS = "http://www.aiim.org/pdfa/ns/schema#"
_PDFA_PROPERTY_NS = "http://www.aiim.org/pdfa/ns/property#"
_SPLIT_FAMILY_SCHEMA = f"""\
<rdf:Description rdf:about="" xmlns:rdf="{_RDF_NS}" xmlns:pdfaExtension="{_PDFA_EXTENSION_NS}">
 <pdfaExtension:schemas>
  <rdf:Bag>
   <rdf:li rdf:parseType="Resource" xmlns:rdf="{_RDF_NS}"
    xmlns:pdfaSchema="{_PDFA_SCHEMA_NS}" xmlns:pdfaProperty="{_PDFA_PROPERTY_NS}">
    <pdfaSchema:schema>BigOCRPDF split output family</pdfaSchema:schema>
    <pdfaSchema:namespaceURI>{_XMP_NS}</pdfaSchema:namespaceURI>
    <pdfaSchema:prefix>{_XMP_PREFIX}</pdfaSchema:prefix>
    <pdfaSchema:property>
     <rdf:Seq>
      <rdf:li rdf:parseType="Resource">
       <pdfaProperty:name>splitFamilyRoot</pdfaProperty:name>
       <pdfaProperty:valueType>Text</pdfaProperty:valueType>
       <pdfaProperty:category>internal</pdfaProperty:category>
       <pdfaProperty:description>File name of the output this PDF is a part of</pdfaProperty:description>
      </rdf:li>
      <rdf:li rdf:parseType="Resource">
       <pdfaProperty:name>splitPartIndex</pdfaProperty:name>
       <pdfaProperty:valueType>Integer</pdfaProperty:valueType>
       <pdfaProperty:category>internal</pdfaProperty:category>
       <pdfaProperty:description>Position of this part, from 1</pdfaProperty:description>
      </rdf:li>
      <rdf:li rdf:parseType="Resource">
       <pdfaProperty:name>splitPartCount</pdfaProperty:name>
       <pdfaProperty:valueType>Integer</pdfaProperty:valueType>
       <pdfaProperty:category>internal</pdfaProperty:category>
       <pdfaProperty:description>Number of parts in the family</pdfaProperty:description>
      </rdf:li>
     </rdf:Seq>
    </pdfaSchema:property>
   </rdf:li>
  </rdf:Bag>
 </pdfaExtension:schemas>
</rdf:Description>"""


@dataclass(frozen=True)
class _SplitFamily:
    """Which part of which split output family one PDF is."""

    family_root: str
    part_index: int
    part_count: int


def ocr_document_json_path(pdf_path: str | Path) -> Path:
    """Return the default structured OCR JSON name for a PDF path.

    Only used when the caller asks for structured JSON without naming a
    destination; nothing writes here on its own.
    """
    path = Path(pdf_path)
    return path.with_suffix(".bigocr.json")


def complete_ocr_document(
    document: OcrDocument,
    *,
    pages_total: int,
    pages_processed: int,
) -> OcrDocument | None:
    """Return structured OCR only when it covers every output page exactly."""
    if pages_total <= 0 or pages_processed != pages_total:
        return None
    if not _document_covers_pages(document, pages_total):
        return None
    return document


def render_ocr_document_json(
    document: OcrDocument,
    pdf_path: str | Path,
    *,
    pdf_fingerprint: tuple[str, int] | None = None,
) -> str:
    """Render structured OCR bound to the PDF it describes.

    Written compact: this is a machine contract, and indentation was 62% of
    the bytes on an 18-page document.
    """
    from bigocrpdf.services.ocr.ocr_document_export import (
        enrich_ocr_document_layout,
    )

    enrich_ocr_document_layout(document)
    pdf_hash, pdf_size = pdf_fingerprint or _pdf_fingerprint(Path(pdf_path))
    payload = {
        "version": OCR_JSON_VERSION,
        "state": "document",
        "pdf": {
            "sha256": pdf_hash,
            "size_bytes": pdf_size,
        },
        "document": _document_to_dict(document),
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"


def write_ocr_document_json(
    document: OcrDocument,
    pdf_path: str | Path,
    json_path: str | Path,
) -> Path:
    """Write structured OCR for *pdf_path* to the requested *json_path*.

    Refuses a document that does not cover every page of the PDF it names.
    Page counts reported by the pipeline are what the caller has; the pages the
    published PDF actually contains are what the file has to describe, and a
    JSON that silently omits pages is worse than no JSON.
    """
    pdf = Path(pdf_path)
    page_count = _validated_pdf_page_count(pdf)
    if not _document_covers_pages(document, page_count):
        raise ValueError(
            f"Structured OCR covers {len(document.pages)} of the {page_count} pages in {pdf}"
        )
    destination = Path(json_path)
    write_text_atomically(
        destination,
        render_ocr_document_json(document, pdf),
    )
    return destination


def publish_ocr_pdfs(
    publications: Sequence[tuple[Path, Path]],
    *,
    overwrite: bool,
    family_root: Path | None = None,
    source: Path | None = None,
) -> list[Path]:
    """Publish staged OCR PDFs to their requested paths and return the paths used.

    A replaced output keeps its access mode; a new one in the folder of
    *source*, the document OCR read, takes the source's mode.

    Each publication is ``(staged_pdf, requested_pdf)``, staged in the
    destination directory. More than one publication is a split output family:
    each part records its family in the PDF's own metadata, so a later
    overwrite can retire the parts it replaces. Parts are published one by one;
    an interrupted run can leave a mixed family that the next run replaces.
    Without ``overwrite`` the whole batch shares one free ``-N`` suffix.
    """
    if not publications:
        return []
    # Canonical targets: retirement compares them with the family root.
    items = [
        (Path(staged), Path(requested).parent.resolve(strict=True) / Path(requested).name)
        for staged, requested in publications
    ]
    parents = {requested.parent for _staged, requested in items}
    if len(parents) != 1:
        raise ValueError("OCR PDF outputs must share one directory")
    directory = next(iter(parents))
    canonical_family_root = None
    if family_root is not None:
        canonical_family_root = family_root.parent.resolve(strict=True) / family_root.name
        if canonical_family_root.parent != directory:
            raise ValueError("OCR output family must use the publication directory")

    source_mode = _mode_of_regular_file_in(source, directory) if source is not None else None
    family_mode = None
    if overwrite and canonical_family_root is not None:
        family_mode = _narrowest_mode(_existing_family_files(canonical_family_root))
    for index, (staged_pdf, requested) in enumerate(items):
        _validated_pdf_page_count(staged_pdf)
        if canonical_family_root is not None and len(items) > 1:
            _write_split_family(
                staged_pdf,
                _SplitFamily(
                    family_root=canonical_family_root.name,
                    part_index=index + 1,
                    part_count=len(items),
                ),
            )
        # Last: the mode can forbid the rewrite above.
        replaced_mode = regular_file_mode(requested) if overwrite else None
        if family_mode is not None:
            mode = family_mode
        elif replaced_mode is not None:
            mode = replaced_mode
        else:
            mode = source_mode
        # Synced before the mode is set: a replaced file's mode may deny its
        # owner the read a sync opens.
        fsync_file(staged_pdf)
        if mode is not None:
            os.chmod(staged_pdf, mode)

    if overwrite:
        published = [
            publish_file_atomically(staged, requested, overwrite=True, synced=True)
            for staged, requested in items
        ]
        if canonical_family_root is not None:
            _retire_stale_family_parts(canonical_family_root, set(published))
        return published

    counter = 0
    while True:
        targets = [numbered_path(requested, counter) for _staged, requested in items]
        if any(os.path.lexists(target) for target in targets):
            counter += 1
            continue
        installed: list[tuple[Path, Path]] = []
        try:
            for (staged, _requested), target in zip(items, targets, strict=True):
                publish_file_exclusively(staged, target, synced=True)
                installed.append((staged, target))
        except FileExistsError:
            # Another writer took one of these names: take this batch's parts
            # back and try the next suffix.
            for staged, target in installed:
                os.rename(target, staged)  # noqa: TID251  # takes back a part this batch published
            counter += 1
            continue
        return targets


def _existing_family_files(family_root: Path) -> list[Path]:
    """The outputs an earlier run left for this family.

    The plain output name is the user's chosen target; a numbered part counts
    only if its own metadata says it belongs to this family.
    """
    numbered_pdf = re.compile(
        rf"^{re.escape(family_root.stem)}-([0-9]{{2,}}){re.escape(family_root.suffix)}$"
    )
    files = [family_root] if os.path.lexists(family_root) else []
    for entry in family_root.parent.iterdir():
        match = numbered_pdf.fullmatch(entry.name)
        if match is not None and _is_split_family_part(entry, family_root, int(match.group(1))):
            files.append(entry)
    return files


def _narrowest_mode(paths: list[Path]) -> int | None:
    """The access every one of the regular files among *paths* allows, or None without one."""
    modes = [mode for path in paths if (mode := regular_file_mode(path)) is not None]
    return functools.reduce(operator.and_, modes) if modes else None


def _retire_stale_family_parts(family_root: Path, active: set[Path]) -> None:
    """Remove outputs of an earlier run that this overwrite replaced."""
    stale = [path for path in _existing_family_files(family_root) if path not in active]
    for path in stale:
        path.unlink(missing_ok=True)
    if stale:
        fsync_directory(family_root.parent)


def _write_split_family(pdf_path: Path, family: _SplitFamily) -> None:
    """Record which split family part this PDF is, inside the PDF."""
    import pikepdf
    from pikepdf.models.metadata import PdfMetadata

    # The prefix the extension schema declares; pikepdf would invent one per element.
    PdfMetadata.register_xml_namespace(_XMP_NS, _XMP_PREFIX)
    with open_pdf(pdf_path, allow_overwriting_input=True) as pdf:
        # The family keys map to no document info field; see remove_pdfa_claim.
        with pdf.open_metadata(set_pikepdf_as_editor=False, update_docinfo=False) as meta:
            meta[_XMP_FAMILY_ROOT] = _xmp_file_name(family.family_root)
            meta[_XMP_PART_INDEX] = str(family.part_index)
            meta[_XMP_PART_COUNT] = str(family.part_count)
            claims_pdfa = "pdfaid:part" in meta
        if claims_pdfa:
            from xml.parsers.expat import ExpatError

            from bigocrpdf.services.ocr.pdf_assembly import remove_pdfa_claim

            try:
                schema = _with_split_family_schema(pdf.Root.Metadata.read_bytes())
            except ExpatError as error:
                # A packet the strict parser refuses (an undefined entity some
                # producers write) cannot declare the schema PDF/A requires for
                # the family keys: the part keeps no claim it would not meet.
                logger.warning(f"Split part {pdf_path.name} is no longer PDF/A: {error}")
                remove_pdfa_claim(pdf)
            else:
                pdf.Root.Metadata.write(schema)
        pdf.save(
            pdf_path,
            object_stream_mode=pikepdf.ObjectStreamMode.preserve,
            stream_decode_level=pikepdf.StreamDecodeLevel.none,
            compress_streams=True,
            force_version="1.7",
        )


def _xmp_file_name(name: str) -> str:
    """*name* as XMP text; a name XML cannot hold is percent-encoded behind a
    slash, which no file name contains."""
    if _XML_TEXT_REFUSED.search(name) is None:
        return name
    return "/" + urllib.parse.quote_from_bytes(os.fsencode(name))


def _file_name_from_xmp(text: str) -> str:
    """The file name *text* holds, as :func:`_xmp_file_name` wrote it."""
    if not text.startswith("/"):
        return text
    return os.fsdecode(urllib.parse.unquote_to_bytes(text[1:]))


def _with_split_family_schema(xmp: bytes) -> bytes:
    """Return *xmp* with the split family schema among its PDF/A extension schemas."""
    from xml.dom import minidom

    document = minidom.parseString(xmp)
    declared = {
        (uri.firstChild.nodeValue or "").strip()
        for uri in document.getElementsByTagNameNS(_PDFA_SCHEMA_NS, "namespaceURI")
        if uri.firstChild is not None
    }
    if _XMP_NS in declared:
        return xmp
    template = minidom.parseString(_SPLIT_FAMILY_SCHEMA)
    [description] = template.getElementsByTagNameNS(_RDF_NS, "Description")
    bags = [
        bag
        for schemas in document.getElementsByTagNameNS(_PDFA_EXTENSION_NS, "schemas")
        for bag in schemas.getElementsByTagNameNS(_RDF_NS, "Bag")
    ]
    if bags:
        # XMP allows one pdfaExtension:schemas property: join its bag.
        entry = description.getElementsByTagNameNS(_RDF_NS, "li")[0]
        bags[0].appendChild(document.importNode(entry, True))
    else:
        rdf = document.getElementsByTagNameNS(_RDF_NS, "RDF")[0]
        rdf.appendChild(document.importNode(description, True))
    # The packet keeps its xpacket instructions and gets no XML declaration.
    return "\n".join(node.toxml() for node in document.childNodes).encode()


def _mode_of_regular_file_in(path: Path, directory: Path) -> int | None:
    """The access mode of *path* when it is a regular file directly in *directory*."""
    try:
        path_stat = os.lstat(path)
        in_directory = Path(path).parent.resolve(strict=True) == directory
    except OSError:
        return None
    if not in_directory or not stat.S_ISREG(path_stat.st_mode):
        return None
    return stat.S_IMODE(path_stat.st_mode) & 0o777


def _read_split_family(pdf_path: Path) -> _SplitFamily | None:
    """Return the split family this PDF declares, if it declares a valid one."""
    import pikepdf

    try:
        with open_pdf(pdf_path) as pdf:
            meta = pdf.open_metadata()
            family_root = meta.get(_XMP_FAMILY_ROOT)
            raw_index = meta.get(_XMP_PART_INDEX)
            raw_count = meta.get(_XMP_PART_COUNT)
    except (pikepdf.PdfError, OSError, ValueError):
        return None
    if not isinstance(family_root, str) or not family_root:
        return None
    try:
        part_index = int(str(raw_index))
        part_count = int(str(raw_count))
    except (TypeError, ValueError):
        return None
    if part_count <= 1 or part_index < 1 or part_index > part_count:
        return None
    return _SplitFamily(
        family_root=_file_name_from_xmp(family_root),
        part_index=part_index,
        part_count=part_count,
    )


def _is_split_family_part(pdf_path: Path, family_root: Path, part_index: int) -> bool:
    """Whether *pdf_path* declares itself part *part_index* of this family.

    The name alone never decides: a file called ``contract-02.pdf`` may be the
    user's own.
    """
    try:
        if not stat.S_ISREG(pdf_path.lstat().st_mode):
            return False
    except OSError:
        return False
    family = _read_split_family(pdf_path)
    return (
        family is not None
        and family.family_root == family_root.name
        and family.part_index == part_index
    )


def _read_sidecar_payload(sidecar_path: Path) -> dict | None:
    """The JSON object in *sidecar_path*, or ``None`` when the file is absent.

    Raises ``ValueError`` for a link, a non-regular file or anything that is
    not a JSON object.
    """
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    try:
        descriptor = os.open(sidecar_path, flags)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise ValueError(f"Invalid OCR JSON {sidecar_path}: {exc}") from exc
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise ValueError(f"Invalid OCR JSON {sidecar_path}: not a regular file")
        with os.fdopen(descriptor, encoding="utf-8") as stream:
            descriptor = -1
            payload = json.load(stream)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid OCR JSON {sidecar_path}: {exc}") from exc
    finally:
        if descriptor >= 0:
            os.close(descriptor)
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid OCR JSON {sidecar_path}: payload must be an object")  # noqa: TRY004  # callers refuse a malformed sidecar by ValueError
    return payload


def _sidecar_describes_pdf(payload: dict, sidecar_path: Path, pdf_path: Path) -> bool:
    """Whether a current-version *payload* holds a document for *pdf_path*.

    ``False`` when it fingerprints another PDF or records OCR as unavailable;
    ``ValueError`` when its PDF metadata or state is malformed.
    """
    pdf_payload = payload.get("pdf")
    if not isinstance(pdf_payload, dict):
        raise ValueError(f"Invalid OCR JSON {sidecar_path}: missing PDF metadata")  # noqa: TRY004  # callers refuse a malformed sidecar by ValueError
    expected_hash = pdf_payload.get("sha256")
    expected_size = pdf_payload.get("size_bytes")
    if (
        not isinstance(expected_hash, str)
        or len(expected_hash) != 64
        or any(character not in "0123456789abcdef" for character in expected_hash)
    ):
        raise ValueError(f"Invalid OCR JSON {sidecar_path}: invalid PDF fingerprint")
    if type(expected_size) is not int or expected_size < 0:
        raise ValueError(f"Invalid OCR JSON {sidecar_path}: invalid PDF size")
    try:
        current_hash, current_size = _pdf_fingerprint(pdf_path)
    except OSError:
        return False
    if current_size != expected_size or not hmac.compare_digest(expected_hash, current_hash):
        return False
    state = payload.get("state")
    if state == "unavailable":
        reason = payload.get("reason")
        if not isinstance(reason, str) or not reason:
            raise ValueError(f"Invalid OCR JSON {sidecar_path}: missing unavailable reason")
        return False
    if state != "document":
        raise ValueError(f"Invalid OCR JSON {sidecar_path}: invalid state")
    return True


def load_ocr_document_json(
    json_path: str | Path,
    pdf_path: str | Path,
    *,
    allow_unverified_legacy: bool = False,
) -> OcrDocument | None:
    """Load structured OCR from *json_path*, if it still describes *pdf_path*.

    Returns ``None`` when the file is absent or describes a different PDF, and
    raises ``ValueError`` when it is present but not readable as our contract.
    """
    sidecar_path = Path(json_path)
    payload = _read_sidecar_payload(sidecar_path)
    if payload is None:
        return None
    version = payload.get("version")
    if type(version) is not int or version not in {
        _LEGACY_JSON_VERSION,
        OCR_JSON_VERSION,
    }:
        raise ValueError(f"Unsupported OCR JSON version: {version!r}")
    if version == OCR_JSON_VERSION and not _sidecar_describes_pdf(
        payload, sidecar_path, Path(pdf_path)
    ):
        return None
    if "document" not in payload:
        raise ValueError(f"Invalid OCR JSON {sidecar_path}: missing document payload")
    document_payload = payload["document"]
    if not isinstance(document_payload, dict):
        raise ValueError(f"Invalid OCR JSON {sidecar_path}: document payload must be an object")  # noqa: TRY004  # callers refuse a malformed sidecar by ValueError
    try:
        document = _document_from_dict(document_payload)
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid OCR JSON {sidecar_path}: {exc}") from exc
    if version == _LEGACY_JSON_VERSION and not allow_unverified_legacy:
        return None
    return document


def _document_covers_pages(document: OcrDocument, page_count: int) -> bool:
    if len(document.pages) != page_count:
        return False
    page_indices = sorted(page.page_index for page in document.pages)
    return page_indices == list(range(1, page_count + 1))


def _validated_pdf_page_count(path: Path) -> int:
    import pikepdf

    with _unchanging_regular_file(path, description="Staged OCR output") as descriptor:
        with os.fdopen(os.dup(descriptor), "rb") as stream:
            try:
                with pikepdf.open(stream) as pdf:  # noqa: TID251  # a stream of the checked descriptor
                    page_count = len(pdf.pages)
            except pikepdf.PdfError as error:
                raise ValueError(f"Invalid staged OCR PDF {path}: {error}") from error
        if page_count <= 0:
            raise ValueError(f"Staged OCR PDF has no pages: {path}")
    return page_count


def _pdf_fingerprint(path: Path) -> tuple[str, int]:
    """SHA-256 and size of the OCR PDF, read as one unchanging file."""
    with _unchanging_regular_file(path, description="OCR PDF") as descriptor:
        digest = hashlib.sha256()
        while chunk := os.read(descriptor, _HASH_CHUNK_BYTES):
            digest.update(chunk)
        size = os.fstat(descriptor).st_size
    return digest.hexdigest(), size


@contextmanager
def _unchanging_regular_file(path: Path, *, description: str) -> Generator[int]:
    """Descriptor of *path*, a regular file opened without following a final link.

    Raises ``ValueError`` for anything but a regular file, and ``OSError`` when
    the file is replaced before it opens or changes while the caller reads it.
    """
    path_stat = path.lstat()
    if not stat.S_ISREG(path_stat.st_mode):
        raise ValueError(f"{description} is not a regular file: {path}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    descriptor = os.open(path, flags)
    try:
        opened_stat = os.fstat(descriptor)
        if not stat.S_ISREG(opened_stat.st_mode) or _file_identity(opened_stat) != _file_identity(
            path_stat
        ):
            raise OSError(f"{description} changed before it was read: {path}")
        yield descriptor
        if _file_state(os.fstat(descriptor)) != _file_state(opened_stat):
            raise OSError(f"{description} changed while it was read: {path}")
    finally:
        os.close(descriptor)


def _file_identity(file_stat: os.stat_result) -> tuple[int, int]:
    return file_stat.st_dev, file_stat.st_ino


def _file_state(file_stat: os.stat_result) -> tuple[int, ...]:
    return (
        file_stat.st_dev,
        file_stat.st_ino,
        file_stat.st_size,
        file_stat.st_mtime_ns,
        file_stat.st_ctime_ns,
    )


def _document_to_dict(document: OcrDocument) -> dict[str, Any]:
    payload = asdict(document)
    # Diagnostics are free-form; every other field is already JSON-typed.
    payload["diagnostics"] = _json_safe(payload["diagnostics"])
    for page in payload["pages"]:
        page["diagnostics"] = _json_safe(page["diagnostics"])
    return payload


def _document_from_dict(payload: dict[str, Any]) -> OcrDocument:
    document = OcrDocument(diagnostics=dict(payload.get("diagnostics") or {}))
    for number, page_payload in enumerate(payload.get("pages") or []):
        field = f"pages[{number}]"
        document.append_page(_page_from_dict(_entry(page_payload, field), field))
    return document


def _entry(value: Any, field: str) -> dict[str, Any]:
    """``value`` as the object the contract has at ``field``."""
    if not isinstance(value, dict):
        raise ValueError(f"{field} is not an object")  # noqa: TRY004  # the loader refuses a malformed sidecar by ValueError
    return value


def _entries(payload: dict[str, Any], key: str, field: str) -> list[tuple[dict[str, Any], str]]:
    """The objects listed under ``key`` of the object at ``field``, each with its own field."""
    return [
        (_entry(value, f"{field}.{key}[{number}]"), f"{field}.{key}[{number}]")
        for number, value in enumerate(payload.get(key) or [])
    ]


def _numbers(values: Any, field: str) -> list[float]:
    numbers = [float(value) for value in values or []]
    if not all(math.isfinite(number) for number in numbers):
        raise ValueError(f"{field} holds a number that is not finite")
    return numbers


def _bbox(values: Any, field: str) -> list[float]:
    """A box of four edges, or none."""
    bbox = _numbers(values, field)
    if len(bbox) not in (0, 4):
        raise ValueError(f"{field} holds {len(bbox)} numbers, not 0 or 4")
    return bbox


def _points(values: Any, field: str) -> list[list[float]]:
    points = [_numbers(point, f"{field}[{number}]") for number, point in enumerate(values or [])]
    if any(len(point) != 2 for point in points):
        raise ValueError(f"{field} holds a point that is not x and y")
    return points


def _page_from_dict(payload: dict[str, Any], field: str) -> OcrPage:
    return OcrPage(
        page_index=int(payload["page_index"]),
        width_px=int(payload["width_px"]),
        height_px=int(payload["height_px"]),
        dpi=int(payload["dpi"]),
        text_results=[
            OCRResult(
                text=str(result.get("text") or ""),
                box=_points(result.get("box"), f"{where}.box"),
                confidence=float(result.get("confidence") or 0.0),
            )
            for result, where in _entries(payload, "text_results", field)
        ],
        lines=[_line_from_dict(line, where) for line, where in _entries(payload, "lines", field)],
        layout_blocks=[
            _layout_block_from_dict(block, where)
            for block, where in _entries(payload, "layout_blocks", field)
        ],
        native_text=str(payload.get("native_text") or ""),
        text_layer_quality=str(payload.get("text_layer_quality") or "absent"),
        retry_level=int(payload.get("retry_level") or 0),
        diagnostics=dict(payload.get("diagnostics") or {}),
    )


def _line_from_dict(payload: dict[str, Any], field: str) -> OcrLine:
    return OcrLine(
        text=str(payload.get("text") or ""),
        bbox=_bbox(payload.get("bbox"), f"{field}.bbox"),
        words=[
            OcrWord(
                text=str(word.get("text") or ""),
                bbox=_bbox(word.get("bbox"), f"{where}.bbox"),
                confidence=float(word.get("confidence") or 0.0),
            )
            for word, where in _entries(payload, "words", field)
        ],
        reading_order=int(payload.get("reading_order") or 0),
        source=str(payload.get("source") or "ocr"),
    )


def _layout_block_from_dict(payload: dict[str, Any], field: str) -> OcrLayoutBlock:
    rows = payload.get("rows") or []
    if not all(isinstance(row, list | tuple) and row for row in rows):
        raise ValueError(f"{field}.rows holds a row that is not a list of cells")
    return OcrLayoutBlock(
        kind=str(payload.get("kind") or "paragraph"),
        text=str(payload.get("text") or ""),
        rows=[[str(cell) for cell in row] for row in rows],
        raw_lines=[str(line) for line in payload.get("raw_lines") or []],
        indent_chars=int(payload.get("indent_chars") or 0),
        y_top=float(payload.get("y_top") or 0.0),
        reading_order=int(payload.get("reading_order") or 0),
    )


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, str | int | float | bool):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, list | tuple | set):
        return [_json_safe(item) for item in value]
    return str(value)
