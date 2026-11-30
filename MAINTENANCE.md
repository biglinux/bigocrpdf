# BigOCRPDF maintenance guide

This document records the implementation contracts a change must keep. Plans,
logs, screenshots and generated benchmark exports stay out of the repository.

## Ownership map

- `src/bigocrpdf/application.py`, `window.py`, and `image_application.py` own
  application lifecycle and top-level GTK state.
- `src/bigocrpdf/ui/` owns presentation, focus, actions, and main-loop delivery.
- `src/bigocrpdf/services/settings.py` owns the flat settings API consumed by the UI.
- `src/bigocrpdf/services/processor.py` owns queue and OCR orchestration.
- `src/bigocrpdf/services/ocr/` owns OCR, PDF inspection, geometry,
  text-layer generation, compression, and worker protocols.
- `src/bigocrpdf/services/export_service.py` and the ODF/Markdown owners implement
  document exports.
- `src/bigocrpdf/utils/config_manager.py`, `durable_writes.py`, history, and
  checkpoint modules own durable application state.
- `usr/share/`, `tools/stage-data.sh`, `pkgbuild/PKGBUILD`, and `default.nix` own
  installed desktop integration.

Name a new module after the domain concept it owns. `utils/` and the
`*_manager.py` modules are not a place for new code.

## Dependency boundaries

| Dependency | Delegate directly | BigOCRPDF must retain |
| --- | --- | --- |
| ppocr-native | PP-OCRv6 detection and recognition, the vertical re-read, the detector's boxes for deskew and its probability map for dewarp | PDF policy, preprocessing policy, retries, process protocol, coordinate mapping, text layer, exports |
| pikepdf/qpdf | PDF object model, page copying, overlays, image access, save options | editor model, page selection semantics, geometry decisions, resource limits, atomic publication |
| GTK 4 / libadwaita | widgets, models, list factories, actions, dialogs, accessibility primitives | application state, callbacks, async lifetime checks, workflow and accessible names |
| OpenCV / SciPy | image transforms, thresholding, contours, interpolation, remapping | parameter selection, document detection, quality gates, fallback order, OCR-coordinate preservation |
| ReportLab | PDF drawing and text primitives | invisible Unicode text placement and mapping OCR coordinates to PDF coordinates |
| odfpy | valid OpenDocument XML and package writing | layout inference, tables/columns, positioned/reflowable export policy |

## Runtime contract

BigOCRPDF is a Linux GTK 4.22+/libadwaita 1.9+ application on Python 3.12+. Python remains responsible for
GTK state, asynchronous delivery, OCR orchestration, and PDF/document models.
Shell is limited to validation, staging, and packaging.

The base runtime includes GTK4, libadwaita, ppocr-native, the text-layer font
Noto Sans from `noto-fonts`, Poppler tools, bubblewrap, pikepdf, Pillow, OpenCV,
NumPy, SciPy, ReportLab, and odfpy. `jbig2enc` is optional; when it is absent,
bilevel output must continue through CCITT Group 4. JBIG2 stays in lossless
generic mode (`jbig2 -p`, never `-s`): symbol coding substitutes look-alike
glyphs.

`services/ocr/ppocr_native.py` owns the OCR engine: it finds the `ppocr-native`
executable and the plans in `PPOCR_NATIVE_PLANS` (default
`/usr/share/ppocr-native`), builds the worker's command line, and holds the one
client of the worker's stdin/stdout JSON-lines protocol: `Worker` for a job's
persistent OCR worker, and `Detector` for deskew and dewarp, which asks that
worker or, in the preprocessing pool, a detect-only worker of its own. The OCR
worker runs with `--gpu` unless the Use the Graphics Card setting or
`--no-gpu` turns it off, and ppocr-native falls back to the CPU without a
usable GPU; the detect-only workers stay on the CPU, so the pool's processes
do not share one GPU. A `--gpu` worker that dies by a signal, or before its
ready line, is started again without `--gpu`. Image OCR runs one worker per
request at normal priority. Each job owns its workers, so one job finishing or
cancelling never touches another's. The worker reads only binary PPM and PGM,
so OCR inputs are written as PPM. Its recognisers run one per physical core,
capped by the resource manager's OCR thread count. A request has a 300 s
deadline, and a cancelled job's waiting request returns within 0.1 s and kills
its worker.

Subprocess calls use direct argv. A zero exit status is authoritative success;
nonzero status, timeout, or signal is an explicit error/cancellation result.

Every Poppler tool that reads a user's PDF (pdfimages, pdftoppm, pdfinfo,
pdftotext, pdffonts, pdfdetach) runs through `utils/pdf_utils.confined`: a
bubblewrap sandbox with no network, IPC or other processes, nothing of the home
directory but the user's fonts, fontconfig settings and font cache (a PDF may
name a font it does not embed), the system read-only, the PDF read-only and
write access only to the job's output directory. The application process
never parses a PDF with Poppler itself; pikepdf/qpdf still does, in process.
The sandbox is probed once per process, by running `pdfinfo -v` the way every
tool runs; without a usable bwrap or user namespaces, or inside Flatpak (whose
own sandbox applies), the tools run unconfined, a warning is logged once per
process and the OCR diagnostics record `sandbox: "none (<reason>)"`. A tool
that fails inside the sandbox has failed: it is never retried unconfined. Files
a tool writes are read only when they are regular files, never links.

The application process decodes no image from outside the app: a few
kilobytes of Flate or JPEG can decode to gigabytes, and the decoders are C code.
Every such image goes to the decoding process, `utils/decoding_child`, which
`utils/decoding_process.DecodingProcess` starts through `confined` with a
cleared environment and no network, dying with its parent. It forks a decoder
per image, with Pillow (libjpeg, OpenJPEG, libtiff, libwebp, libavif) or
pikepdf, whose address space is limited to what the image's declared samples
need, whose CPU time to `IMAGE_DECODE_TIMEOUT_SECS` per image, and which
leaves no core dump. The parent reads each answer within that time and refuses
one that is not an image of an allowed mode within the request's pixels, so a
decoder an image took over cannot make it buffer more. A decoder failure, a
limit or the timeout is a refusal (`ImageDecodeError`), never an exception that
fails the job; the OCR diagnostics record `image_decoder: "ready"`, or
`"unavailable (<reason>)"` with one warning when the process cannot run.

`services/ocr/pdf_image_decoder.PdfImageDecoder` is the one decoder for an
image XObject and for the JPEG and JPEG 2000 files `pdfimages` writes as
stored; an OCR job and a compress run each own one, and the scanned-page
workers one per process. An XObject is copied raw into a PDF of its own and
decoded by the PDF image model, `services/ocr/pdf_image_child` (color space,
/Decode, Flate, LZW, CCITT, JBIG2, DCT, JPX), imported into the decoding
process at its first PDF image; jbig2dec runs inside it on memory files. A
scanned page's photo past the pixel budget is decoded at a reduced JPEG scale.
A stream must hold the format its filter names: a PDF reader shows nothing for
a PNG or SVG under /DCTDecode. A JPEG is read as stored, whatever its Exif
orientation says, as a PDF draws it. A decode ends at once when its job is
cancelled. An image's masks are never decoded, and pages whose images have
masks or a Separation or DeviceN color space are rendered by Poppler instead.

An image file a person gives the app (queue, editor, page export, image OCR)
is read only through `utils/image_pages.ImageFile`, which opens it once and
has the decoding process read only the Pillow format its extension names. A
TIFF makes at most `DEFAULT_MAX_PDF_PAGES` pages, counted before any is
decoded. A page comes upright and in mode 1, L or RGB. Decoding blocks, so it
never runs on the GTK main loop. A PDF page made of an image is one point per
pixel, whatever its size, and keeps the image's data: a JPEG is drawn as
stored, turned by the page's matrix, its Exif, XMP, comments and other
metadata left out; bilevel pages are CCITT G4, gray and lossless color pages
Flate, and only color pages whose data was lossy (JPEG, lossy WebP, AVIF, a
JPEG-compressed TIFF) are encoded as JPEG again.

## OCR and PDF invariants

- The supported recognition model is PP-OCRv6 small with its unified language
  coverage, so there is no per-language model to choose.
- OCR configuration, including DPI, thresholds, detection resolution, and render
  limits, travels through `OCRConfig`; do not rebuild a partial settings object.
- Unicode searchable PDFs use real extractable text. Validation must include
  `pdftotext`, not only inspection of internal strings.
- The text layer preserves page geometry and keeps OCR/native-text detection
  working after crop, deskew, dewarp, rotation, and mixed-content processing.
- PDF resource limits and hostile-input checks remain enforced.
- An OCR run publishes exactly one file: the PDF. Nothing else may appear beside
  a user's document. Structured OCR is written only where the caller names it
  (`ocr --sidecar-json [FILE]`) and read back only when the caller names it
  (`export-* --from-json FILE`). Without it, TXT, Markdown, and ODT export read
  the PDF's own text layer.
- Structured OCR JSON stays bound to the PDF by byte size and SHA-256, so a file
  that describes a different PDF loads as nothing rather than as stale text.
  Version 1, and the `unavailable` marker written by older versions, decode only
  as "no structured OCR"; version 1 needs the explicit `allow_unverified_legacy`
  opt-in and is never authoritative. The payload is written without
  indentation by contract.
- Split output parts record their family in the PDF's private XMP namespace
  (`splitFamilyRoot`, `splitPartIndex`, `splitPartCount`). This is what makes
  retiring superseded parts safe: a numbered file name is not proof of
  membership, and a user's own `contract-02.pdf` must never be retired.
- Positioned ODT keeps editable text at page coordinates; reflowable ODT keeps
  paragraphs, tables, and columns. TXT, Markdown, and ODT keep every page,
  empty ones included, so page labels and breaks follow the PDF. ODT pages take
  each page's displayed size, after `/Rotate`, because `pdftotext` places words
  in that box.
- Scanned pages go through OCR in chunks. With more than one preprocessing
  worker, the next chunk is extracted and queued for preprocessing while the
  current one is read; the chunks take two directories in turn, and a chunk's
  extracted images go once its preprocessing is done, each page's OCR input
  once its OCR is read. A stop, a cancel or an error queues nothing more.
- A page that cannot be read stays in the output without its text, and the
  output is published: `ProcessingStats.failed_pages` holds each such page
  and its cause, the CLI logs them as a warning and exits 0, and the window
  lists them on the file's row and in the completion dialog. A document none
  of whose pages could be read fails, as does an unreadable input file.
- Pillow opens the images extracted from a user's PDF only in the formats
  `utils/pdf_utils.py` allows: it picks a decoder from the content, whatever
  the file is called.

OCR or geometry changes require a focused regression plus a representative
benchmark. File-size or line-count pressure alone is not a reason to rewrite an
algorithm.

## Durable state

Published documents are user data; configuration, history, checkpoints and
dialog flags are program state. The queue lives only in memory: a checkpoint,
not the queue, carries an interrupted run to the next start, and startup
removes the `selected-file` list earlier versions kept the queue in.

- Every write goes to a temporary file in the destination directory and is
  renamed over the target, so a reader sees the old or the complete new file.
- Documents are fsynced before the rename and their directory after it, so a
  power cut also leaves one of the two. Program state is never fsynced: losing
  its last seconds costs nothing, and its loaders fall back to defaults.
- A new document gets the mode the umask and the folder's default ACL give any
  new file, and a new OCR output beside the document it read takes that
  document's mode; new program state is readable by its owner only. A replaced
  file keeps its mode, and its temporary file is never readable by more people
  while it is written.
- Program state named by a symbolic link (a dotfile manager's link) is read,
  replaced and removed at the link's target, so the link stays: only the user
  writes the program's configuration and state folders, so a link there is no
  attack. A document's path is not followed: saving over a link replaces the
  link.
- Settings a link names in a folder not there yet (an unmounted disk or vault)
  load as defaults; once the file appears, the next reload or save keeps its
  values and adds only the person's edits. History that exists but cannot be
  read is not saved for the rest of the session.
- Within one run, and across the runs that resume it, no two inputs write the
  same output or TXT copy: a name an earlier input took gets the first free
  `name-N`, and a resumed run's checkpoint keeps the files already finished.
- Without overwrite an existing name is never replaced: a file gets the first
  free `name-N`, and a split output's parts all share one suffix. Where the
  filesystem lacks rename flags (FUSE, NFS) or hard links (vfat) the no-replace
  install falls back to a link or an exclusive placeholder.
- A split output publishes its parts one by one. An interrupted run can leave a
  mixed family; the next overwrite replaces it, and stale parts are removed only
  when their own XMP metadata names this family and part.
- Existing configuration keys and migrations remain readable unless a documented
  migration with rollback replaces them.
- Corrupt or partial input must not destroy the last readable state.
- Destructive operations are idempotent and scoped to product-owned temporary
  paths or an explicitly confirmed user target.
- A job's temporary directory and an output's staging folder are named with
  the owner's PID and host, and the owner holds a lock on the directory while
  it lives. A new job removes such a directory only when it belongs to this
  user, its process on this host is gone and nobody holds its lock.

## UI contract

The main journey is queue -> settings -> processing -> results. The image journey
is source selection/capture -> processing -> copyable result. Visible state comes
from the queue, dependency probe, worker outcome, and editor model; the UI must not
announce readiness or success before those sources resolve.

Render information already held by the caller immediately. File page counts,
Poppler metadata, thumbnails, and other I/O must not block the GTK main loop.
Worker results may update only a still-live row/document. Images queued in
the main window become PDFs on one worker, in the order asked: an image on
its way counts as queued, OCR waits for it, and its PDF joins the queue only
while the window is open on the queue.

Required controls are keyboard reachable and have stable AT-SPI names. Icon-only
actions have a matching accessible name and native tooltip. Status changes need a
real accessible event; an invisible label is not proof of an announcement.

Use native GTK/libadwaita components and theme tokens. Do not add visual decoration
or custom transient widgets when the toolkit already owns the interaction.

The supported floor is what Ubuntu 26.04 LTS ships: GTK 4.22 and libadwaita
1.9. It is not the version we develop against. A future AppImage builds on
Ubuntu 26.04, so it carries the same floor. `tests/test_api_floor.py` reads the
installed introspection data and fails when the code uses a GTK or libadwaita
class, function, constructor, method, property or enumeration member
introduced after `_MIN_GTK_VERSION` or `_MIN_ADW_VERSION` in
`bigocrpdf/__init__.py`. It needs `Gtk-4.0.gir` and `Adw-1.gir` in
`/usr/share/gir-1.0` and skips without them, so a release run must show it
passed.

pikepdf is the exception: the code needs 10.14 (its exception hierarchy under
`PikepdfError`, `Page.rotation`, image masks applied by `as_pil_image`), and
Ubuntu 26.04 ships 10.3, so an install there takes pikepdf from PyPI and the
AppImage will bundle it. The floor in `pyproject.toml` is the oldest release
the whole test suite passes on.

Every symbolic icon the interface references is bundled as a `hicolor` theme
under `src/bigocrpdf/resources/icontheme/`, which `utils/icons.py` appends to the
icon search path during application startup. Every theme's lookup chain ends at
hicolor, so the bundle fills names the host theme lacks, on any host and inside
an AppImage, while the user's theme keeps priority. Adding an `icon-name` means
adding the matching SVG; `tests/test_icons.py` enforces this in both directions.

Changed user-visible journeys require all three forms of evidence:

1. a rendered 1280x720 screenshot review;
2. AT-SPI roles, names, states, and actions;
3. the real action's observable side effect.

Measure 25, 100, and 500 queue/editor objects before considering list
virtualization. Keep the current structure when it meets the measured budget.

## Internationalization and desktop metadata

`locale/bigocrpdf.pot` and `locale/*.po` are the gettext text sources. Compiled
MO files are build artifacts produced by `tools/stage-data.sh` and are not
versioned. A source run therefore finds no catalog in the checkout and uses the
installed one; to check a catalog change, stage it and point the application at
the result:

```bash
bash tools/stage-data.sh "$TMPDIR/stage"
BIGOCRPDF_LOCALE_DIR="$TMPDIR/stage/usr/share/locale" LANGUAGE=pt_BR PYTHONPATH=src python3 -m bigocrpdf
```

Translations embedded in `.desktop` files (applications and KIO service menus)
and Nemo actions remain in those files. They are not extracted to or generated
from PO catalogs, and staging copies them unchanged.

Every PO must validate without fuzzy, obsolete, or untranslated entries. Preserve
placeholders, plural forms, Pango/XML markup, and accelerators.

`utils/i18n.py` resolves the catalog directory at runtime, in this order:
`BIGOCRPDF_LOCALE_DIR`, `$APPDIR/usr/share/locale`, `$TEXTDOMAINDIR` (exported by
the AppRun that appimage-creator generates), directories walked up from the
installed package, then `sys.prefix` and `/usr/share/locale`. A candidate only
counts when it actually holds `*/LC_MESSAGES/bigocrpdf.mo`, so a relocatable
build never silently falls through to a stale host catalog. The domain is bound
on both `gettext` and the C library, the latter covering strings GLib translates
on our behalf.

## Benchmarks

Benchmark sources and commands live in `benchmarks/prepare_benchmark_datasets.py`,
`benchmarks/ocr_benchmark.py`, `benchmarks/validate_text_layer.py`, and
`benchmarks/compare_benchmarks.py`. Raw datasets and generated PDF/ODT/TXT/Markdown
exports stay outside the repository. Keep only compact READMEs, manifests, JSONL,
CSV, and JSON summaries needed to interpret or reproduce a run. Recorded
reference points are in `benchmarks/baselines/README.md`.

Do not report a roadmap, read document, or generated artifact as implemented
behavior. A new performance claim includes command, dataset manifest, environment,
before/after metrics, and failure count.

## Validation and release

Run the canonical local gate:

```bash
bash tools/validate.sh
```

The gate covers Python compilation, Ruff, formatting, Pyright, gettext freshness
and completeness, staged desktop/AppStream data, ShellCheck, shfmt, pytest, and the
frozen CLI/settings compatibility snapshot in `tools/compatibility-baseline.json`.
It runs locally before a release: the CI workflow only triggers the package
builds, and the PKGBUILD has no `check()`. Arch's GTK is newer than the 4.22/1.9
floor; `tests/test_api_floor.py` keeps the code within it.

Before release, also run `bash tools/quality.sh` with ppocr-native and its plans
installed, or with `PATH` and `PPOCR_NATIVE_PLANS` pointing at a build: it holds
the one test that drives the real worker through the protocol. Build and inspect
the Arch package, run `nix flake check` and `nix build` in a working Nix
environment, inspect installed file ownership and permissions, and exercise the
installed package in a disposable VM. Verify KIO, Nemo, Nautilus, desktop
launchers, OCR without `jbig2enc`, and a real Unicode `pdftotext` round trip.

## Reduction policy

Prefer deletion, direct imports, and existing owners. A new file or abstraction is
acceptable only when it removes more duplicated behavior and shortens callers.
Tests cover distinct observable regressions, not getters, constants, wrappers,
private call order, or toolkit behavior. A compiler, type checker, authoritative
metadata validator, or existing public-flow test is sufficient for mechanical
changes it completely covers.
