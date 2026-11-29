# Changelog

All notable user-visible and release-engineering changes are documented here.

## Unreleased

- The vintage look shows on pages that draw more than one image or text of their own, read from a render of the whole page. Closing the last window, or quitting, while extracted text is saved no longer loses the file, from the text viewer too. A photo stored as a JPEG page at its stated resolution keeps its exact size and shape when it is decoded smaller, and a form a page draws both hidden and shown counts as the page's own text.
- Open, read and show files whose name is not valid UTF-8, as in old archives or shares mounted with the wrong encoding: the commands and the OCR pipeline failed on them, the window failed to list, title or report them, and their text read from images was not corrected by the page's own words. The bytes that do not decode show as `�`. A split output so named still has its old parts removed when it is written over, a destination or text folder so named is kept and shown, and a Markdown export of such a file keeps its front matter.
- The image window keeps the title of the result it shows: a pasted image or a capture takes the app's name, and a read that is cancelled or fails keeps the earlier image's.
- Require pikepdf 10.14 or later; older releases lack APIs the code calls. A photo whose Exif block is damaged becomes a page as stored instead of being refused, a flipped page saves past an annotation whose geometry is malformed, a foreign OCR layer that writes its render mode as `03`, `+3` or `3.0`, or sets it once for all its lines, is replaced, and a damaged saved editor state opens the file fresh. `export-txt`, `export-md` and `export-odf` refuse to write their default destination when it is their input, such as a PDF named `scan.txt`, as they refuse such an `--output`.
- Keep an earlier OCR layer on the pixels it was placed on when an enhanced image is shared by several pages: the enhanced pixels go into a copy that only the page read again draws. A layered scan whose text is a stencil or a soft mask covering the page is read from its text, not from the blank background under it.
- Compress no longer makes a file larger: an image several pages share is compressed once for all of them, an image's ICC or calibrated color profile is kept, and a file saving again would not make smaller is published unchanged. A refused page command leaves no new folder behind, `merge` names a missing input, and every message these commands print can be translated.
- Size PDF pages made from images by the resolution the file states: a 300 dpi scan of 1700x2200 pixels is a 5.67 x 7.33 inch page instead of a 23.6 x 30.6 inch one. An image stating no resolution keeps one point a pixel.
- Image OCR reads an image file over 24 megapixels reduced to that size, its shape kept, instead of refusing it with a message about a setting that does not govern it.
- Quitting waits for every file an editor writes: a split, a save or an exported page; and for extracted text being saved, whose window stays open with the error when it fails. Quitting during a split used to stop it partway, some parts published. An editor that holds unsaved edits is still named in the one quit question.
- Save Page as Image and Save Page as PDF write the page turned and flipped as the editor shows it. Editor pages are numbered by their place in the document, Shift+F10 or the Menu key opens a focused page's menu, the Unsaved Changes alert offers Cancel, and keys typed in a dialog over the editor no longer edit the pages behind it. Rotating or flipping many pages no longer rebuilds every page: 179 ms instead of 693 ms for 200 pages.
- The OCR output of a pasted image goes to the destination folder, or to Documents, named `Pasted image <date time>`, instead of the temporary folder. A processing history lists the files read, from the main menu.
- After a resume, every part of a split output keeps its TXT copy, and two inputs of the same name never replace an unrelated file. Files already in the queue are named in a notice, reason first, also inside a larger paste or drop.
- The result rows' Open and Show in File Manager buttons look different, check boxes in selection mode read their file name, a file with no text found shows a status page instead of a message posing as its text, and Save TXT proposes the document's name and folder.
- Illustrations stay sharp at scale 2, the image window's buttons show their icons, and closed welcome and PDF output dialogs free their memory.
- Closing an editor while a page preview renders no longer hangs it. Each image window is titled after its image; without the OCR engine, opening several images opens one window, whose Open Image and Screen Capture say why OCR cannot run, as Start OCR does. Editor notices reach screen readers, an image that cannot be added is named as the queue names it, and a pasted image that cannot be written is reported in the window's language. The history shows entries dated past the year 9999, OpenDocument exports take the document's name, and Export Selected opens in the folder of the selected files.
- `--pdf-mode` and `ocr --pages` say what they do in `--help`, and the GUI log, like the CLI's, keeps each record on one escaped line.
- Available memory is read from `/proc/meminfo` alone: the optional `python-psutil` dependency read the same value.
- Keep links, highlights and stamps on what they mark when OCR redraws a page from its corrected image: they follow a page turned upright, a rotation made part of the page, trimmed borders and a page box that does not start at the origin. After dewarp, perspective or deskew, which no such move follows, they are left out instead of marking other text. A redrawn page keeps the size its PDF gives it through a user unit; it came out smaller by that factor.
- Read the images of a page that a PDF rotation shows turned as they are shown, and place their text on them; on such pages, and on pages whose box does not start at the origin, the text landed beside the words. OCR text of a scanned page whose box does not start at the origin lands on its words too, instead of off the page by that offset. Text read from images also lands in place on pages whose content closes more graphics states than it opens. Enhancing an embedded JPEG 2000 that holds its own transparency keeps it as it is, instead of covering the page with an opaque image.
- Replace an earlier OCR layer only once every image of its page was read: a page with an image that cannot be decoded, or whose render fails, keeps its whole layer and is reported, and text read from an image no longer gives way to the old OCR text under it, also in `auto_verified` mode. Full OCR of an editor-merged file no longer gives a typed page's figure text twice.
- Treat text a PDF draws inside a form, or with the `'` and `"` operators, as the page's own text: such PDFs were read as scans. Replacing an OCR layer also removes one another tool drew through a form.
- Split by size, pages or ranges, and the OCR maximum file size, keep in each part only the images and fonts its pages use: pages sharing one resource dictionary made every part as large as the whole document.
- Photo perspective correction keeps the proportions of a page tilted about one axis within 2% at a 20 degree tilt, instead of making it about 15% shorter.
- Quit asks once, naming every editor with unsaved changes, and Discard and Quit closes every window; an editor writing a file finishes its save first, and one still reading files it adds is part of the question: a help or error dialog open in a window used to swallow Ctrl+Q, and closing that editor later quit the whole application. `bigocrpdf --edit` keeps the other images when the first cannot be read, and Compress and split offer names taken from the image, as `compressed_photo.pdf`.
- Open the window with default settings and the settings banner when `settings.json` cannot be read or `~/.config/bigocrpdf` cannot be created, instead of an error dialog or no window at all; the file is never written over. Try Again, once the file can be read, keeps the settings it holds and adds only the ones changed meanwhile: it used to write defaults over every setting, such as the DPI and Use the Graphics Card. A save no longer writes back settings left unchanged, so it keeps a newer value another running instance saved, and a Reset Settings that cannot write the file changes nothing and says why. Applying an editor's changes after its file left the queue is refused, instead of the edit coming back when the file is queued again.
- Keep images as they are when they become PDF pages, in the queue, the editor and Save Page as PDF: a JPEG keeps its own data, turned by the page as its orientation says; a black-and-white scan stays CCITT Group 4; gray and PNG pages are stored losslessly; only color pages of a WebP, an AVIF or a mirrored JPEG are encoded as JPEG again, at quality 92. Every page was a JPEG at quality 75 before, a fax page included: a 50-page fax TIFF makes a 3.4 MB PDF instead of 25.8 MB, ten 12 MP photos one of 40 MB instead of 15.5 MB.
- Decode every image from outside the app, image files and the images of PDFs, in a process confined like the PDF tools, limited in memory and CPU time, never in the window's own process. An image whose content is another format than its name says, such as a JPEG named `.png`, is refused. Saving ten 12 MP photos from the editor peaks at 235 MB instead of 991 MB, and a 50-page fax at 90 MB instead of 873 MB.
- A PDF made of a photo no longer carries the photo's Exif, XMP or comments, such as where it was taken or the camera's serial number; the picture itself is kept as it was.
- Images of any size become PDF pages: a long screenshot or a 2x2 icon failed to convert. A lossless WebP is stored losslessly and a JPEG-compressed TIFF as JPEG.
- Files opened while the window shows processing or results are refused with a message instead of being dropped, and closing the window stops an image conversion in progress.
- Pages whose images use spot colors (Separation or DeviceN) are rendered for OCR instead of skipped.
- Show "Converting Images…" on the Start button while added images become PDFs, and start OCR only after: a merge finishing after Start used to join the running batch. Images convert in the order they were added, an image still converting counts as queued, and PDFs added with images show at once.
- Image OCR reads the first frame of an animated GIF or WebP instead of refusing it; a TIFF of several pages is still refused.
- Save Page as Image renders a page whose image is drawn turned or mirrored, or that has a rotation, instead of saving the image upside down.
- Declare PDF/A on a file that already claims a PDF/A level once it passes the same checks as any other; it used to be refused and published still claiming its old level. Output the app changed, split parts included, keeps no PDF/A claim it did not check, and a file published unchanged keeps its own.
- The application and `bigocrpdf-cli` no longer crash at exit, after every file is written, when OpenCV's thread library (oneTBB) unloaded a library still running its exit handler.
- Require GTK 4.22 and libadwaita 1.9 or newer, as Ubuntu 26.04 LTS ships, instead of GTK 4.14 and libadwaita 1.5.
- Store black-and-white page images with lossless JBIG2: symbol coding drew the characters it judged alike from one shape, so a page could show another digit or letter than the scan, as Xerox copiers once did. Ten scanned pages take 282 KB instead of 98 KB, still half of what CCITT Group 4, used without `jbig2enc`, takes.
- `bigocrpdf-cli ocr --image-format` takes `original` or `jpeg`: `png` and `webp` gave JPEG page images anyway. Scripts that pass them must drop the option or pass `jpeg`. Pages drawn from their processed image are written as JPEG once, by the preprocessing worker, instead of as PNG and then converted.
- Name each output after its file alone: every file after the first in the queue was named `<name>-ocr-<position>.pdf` (`b-ocr-2.pdf`), and a resumed session renumbered them. A number is added only when two files of one run would get the same name, as two `scan.pdf` from different folders saved to one folder; with Use Original Filename and overwrite on, the second used to replace the first.
- Add, remove and reorder queued files when the settings folder cannot be written or the disk is full: the queue, which never outlived the window, is no longer written to `~/.config/bigocrpdf/selected-file`, and such a change was refused.
- Read and save settings, history and the resumable session through a symbolic link, as dotfile managers such as GNU Stow, chezmoi or home-manager make: a linked `settings.json` was replaced by a file of default settings.
- Save TXT, Markdown and ODT exports, merged and split PDFs and editor saves with the permissions new files get from the umask, as the OCR PDF already was: they were readable by their owner only, also in a shared folder.
- Open images from PDFs, screenshots and other files only in the formats OCR reads, so a crafted image cannot reach a decoder that runs an external program such as Ghostscript. OpenCV refuses images over the same pixel limit as Pillow.
- Show file names and PDF metadata as plain text: a name or title holding `<` or `&` was shown as markup or not at all. A file whose name starts with a dash reaches the PDF tools as a file, never as an option.
- Read PDFs in a sandbox: the Poppler tools that parse a PDF for page images, renders, text and metadata run under bubblewrap, without network, writing only to the temporary folder that receives their output and seeing nothing of the home directory but the user's fonts, fontconfig settings and font cache. The window no longer renders PDFs with Poppler in its own process. Without a usable bwrap they run as before and the OCR diagnostics say so. Depends on `bubblewrap` instead of `poppler-glib`.
- Read text on the graphics card by default, through Vulkan, and on the processor when there is no usable one. A 10-page 300 dpi scan takes 6.9 s instead of 11.8 s on a Core i5-13400 with a GeForce GTX 1660 Ti, with the same text. Turning off Use the Graphics Card in the advanced settings, or passing `bigocrpdf-cli ocr --no-gpu`, keeps OCR on the processor, and a worker that crashes on the graphics card is started again on the processor. Needs ppocr-native 26.11.06-1615 or newer.
- Extract and preprocess the next pages while the current ones are read, so the OCR engine no longer waits between batches of pages. A 177-page scanned book takes about 115 s instead of 145 s with a GeForce GTX 1660 Ti, with the same text. Machines with a single preprocessing worker, which budget memory for one batch, still prepare one batch at a time.
- Delete each page's OCR input as soon as the page is read and each batch's extracted images once they are processed, so temporary disk use stays near two batches of pages however large the PDF: about 230 MB instead of 630 MB on a 177-page scan.
- Quit the application on SIGTERM or SIGHUP, at logout or shutdown, the way closing its window does, and stop `bigocrpdf-cli` on them the way Ctrl+C does: a running OCR job is cancelled and its workers and temporary files are cleaned up instead of being left behind. A job's temporary folder now carries its process ID, so the next job removes one left by a run that was killed or crashed.
- Keep scanned pages the way the PDF shows them when it draws the page image turned or mirrored, also from inside a form XObject. Such pages came out upside down or mirrored after OCR.
- OCR PDFs that hold an image over 128 MP instead of refusing the whole document. A JPEG photo of that size, as 200 MP phone cameras take, gets the same corrections as any other page; an image of that size in another format gets no geometric correction. Image OCR reads such photos instead of refusing them.
- Render a page too large for the 45 MP render budget at whatever resolution fits it, instead of stopping the whole document: a photo saved at 72 dpi or none makes a page metres wide. A page that still yields no image is reported as unread and the following pages are read as usual.
- Publish the output when some pages cannot be read, with those pages kept without their text, instead of failing the whole document. The command line warns which pages and why; the window marks the file and lists the pages and causes when processing ends. A document none of whose pages could be read still fails, unless its pages keep text of their own: a typed page whose only picture cannot be decoded is published.
- OCR fax (CCITT) scans whatever filesystem holds the temporary folder: on btrfs or ext4 every such page failed as unreadable.
- Keep photos and logos in color on a page that also holds a black-and-white scan, and keep a color page in color after deleting an earlier page in the editor; both used to become 1-bit images.
- Apply the editor's rotations and deletions to PDFs that already hold text, and keep the original of every page the text layer leaves blank when the output re-encodes images, instead of publishing it blank. Split parts keep the PDF/A claim and the page layout.
- Turn sideways pages the right way up: a page found sideways is read both ways and keeps the reading with more text, with its image turned to match. Of 100 benchmark pages turned a quarter left or right, none ends upside down instead of 35, and 79 instead of 34 come out upright; pages already upright are read as before. Each sideways page takes one more read, about 1.1 s with a GeForce GTX 1660 Ti, while finding the orientation takes 0.06 s per page instead of 0.33 s.
- Store page images as plain JPEG: they were wrapped in ASCII85 and took 25% more space.
- Preprocess pages faster with identical output: the scanner effect, the orientation energy test and border cleanup use OpenCV's vector kernels and lookup tables, and pages kept as the original image skip the appearance effects. A 20-page scan takes 12.4 s instead of 15.2 s (median of three, GeForce GTX 1660 Ti), with the same text; `--denoise` preprocessing takes 23.8 s instead of 100.6 s on 50 documents and reads them slightly better. The window opens in 0.43 s instead of 0.7 s, using 107 MB instead of 161 MB, because OpenCV loads only when needed.
- Open the window when the settings cannot be saved, and recover a settings file that is not valid UTF-8 instead of failing at start.
- Keep blank pages and each page's own size in TXT, Markdown and ODT exports. Markdown page breaks are now `***` instead of `---`, which tools read as front matter at the top of a file; scripts that split on `---` must change.
- `bigocrpdf-cli` page commands and `split --ranges` refuse pages or ranges outside the document, or given twice, and exit 1 instead of writing part of the result; usage errors exit 2. `ocr` prints the notes a run leaves, and refuses `--sidecar-json` with `--dewarp-only`, which reads no text. `edit` opens the full editor.
- In the PDF editor: Ctrl+Q asks before discarding unsaved changes, saving a document with every page excluded is refused, the Page Layout choice reaches OCR, photos show upright, multi-page TIFFs keep every page, and a PDF whose page tree loops no longer hangs the editor or OCR.
- The text viewer's Copy copies, export asks once before replacing a file, closed viewers free their memory, and the processing page fits narrow windows and long file names.

## 4.0.0 - 2026-10-13

### OCR engine

- Read pages with [ppocr-native](https://github.com/biglinux/ppocr-native), PP-OCRv6 in plain Rust, instead of RapidOCR on OpenVINO, and straighten pages with its detector. A 30-page scanned PDF takes 110–116 s instead of 216 s on an 8-core laptop, at a peak of 2.5–2.8 GB instead of 17.3 GB of memory, with the same character error rate.
- Remove RapidOCR, OpenVINO, ONNX Runtime and the GPU backends, and with them the `bigocrpdf-cli ocr` options `--engine-type`, `--model-type`, `--rec-batch-num`, `--use-textline-cls`, `--gpu-backend`, `--gpu-device-id`, `--gpu-fp16` and `--no-gpu-fallback`. Scripts that pass them must drop them.
- Remove the language selection: PP-OCRv6 reads Chinese, English, Japanese and Latin-script languages with one model.
- Add `--full-resolution` and `--no-full-resolution` to `bigocrpdf-cli ocr`; full-resolution detection stays off by default.
- Stop lines on low-contrast scans from being read as blank, and stop one vertical line from disabling detection on the pages after it.
- Run OCR on the page without the scanner effect, which only changes how the page looks, and make the effect turn paper texture white instead of into black speckle.
- Place OCR text of skewed lines on mixed-content and embedded-image pages on the line's own baseline and glyph height, as on scanned pages.
- Restore perspective correction, which did nothing with NumPy 2.

### Searchable text

- Write the text layer in Noto Sans from `noto-fonts`, so Greek, Cyrillic and extended Latin words stay searchable and copyable. A missing font fails the job instead of falling back to Helvetica, which dropped every character outside Latin-1. `BIGOCRPDF_TEXT_FONT` names another font file.
- Write lines with Chinese or Japanese characters in WenQuanYi Micro Hei when `wqy-microhei` is installed (`BIGOCRPDF_CJK_FONT` names another file).
- Publish one file per OCR run: the structured OCR JSON is written only with `ocr --sidecar-json [FILE]` and read only with `export-* --from-json FILE`.
- Fix inverted pages in Black & White output when `jbig2enc` is absent.

### Exports

- Keep double-spaced pages as paragraphs in text, Markdown and ODT exports instead of one paragraph per line.
- Export detected headings as ODT headings, which gives the document an outline and a table of contents.
- Stop the fixed-layout ODT from overlapping its own lines, and give it the page's real size.

### Interface

- Write the PDF editor's merged or saved PDF in the background: the window keeps responding and shows Saving…, closing it waits for the save, and a failed save says why. The standalone editor saves unsaved changes through Save As.
- Keep `--edit` working when BigOCR PDF is already running, so Create PDF from the file manager opens the editor.
- Accept `--debug` and `--verbose` in the graphical application.
- Clear the finished queue when returning to the start screen.
- Show file sizes in translated units with the decimal multiples the file manager uses, and counts with the locale's separators.
- Give the image OCR window a main menu with Keyboard Shortcuts (Ctrl+?) and About.
- Keep the text order of a screen capture, and open Spectacle's region selector directly on KDE Plasma.
- Use the icon theme the user chose, with bundled icons only for names it lacks.
- Name editor pages and other controls for screen readers.
- Complete the translations in every catalog and fix plural forms that showed both forms at once.

### Files and packaging

- Replace files with a plain atomic rename, which keeps settings after a crash during a save and works on sshfs, NFS and OverlayFS. An interrupted save in an earlier version may have left a hidden `.bigocr-publish-*` file next to an output: it holds the previous version and can be renamed back.
- Require `ppocr-native` and `noto-fonts` in the Arch package, and drop the RapidOCR and OpenVINO packages from its dependencies.
- Build the Nix package against GTK 4.14 and libadwaita 1.5, the floor the application checks at startup.

## 3.0.0 - 2026-08-02

- Use the current libadwaita shortcuts dialog instead of the deprecated GTK widget.
- Validate GTK 4.22 and libadwaita 1.8 before importing the graphical applications.
- Use OpenVINO's public Python API for backend availability checks.
- Fix AVIF pages being accepted by the editor but treated as PDF input during save.
- Align desktop, KIO, Nemo, and Nautilus MIME types with the formats each workflow accepts.
- Make the Arch package version deterministic and pin the fallback Git source to the release tag.
- Correct Arch and Nix Poppler dependencies, Nix data paths, runtime command lookup, and ICC profile discovery.
- Enable PDF/A metadata preparation by default, with an explicit regular-PDF opt-out, and document that formal conformance requires external validation.
- Require a Pillow version that can decode AVIF when built with libavif support.
- Normalize gettext revision headers and validate all catalogs against the template.
- Add release hygiene checks for bytecode, compiled translations, and generated package metadata.
- Remove generated Python metadata, bytecode, and unused npm placeholder files from the source release.
- Replace the refactoring plan with current architecture and maintenance documentation.
