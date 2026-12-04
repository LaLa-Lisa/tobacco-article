# dataset_review (GPUI)

Desktop prototype for checking how tobacco was detected and segmented on each
photograph of the dataset, correcting the active mask, and exporting the reviewed
dataset.

![Review feed](docs/page1.png)

The interface is available in Russian and English. The **RU / EN** switch in the
header changes it immediately and is remembered in `state/language.txt`; user
data such as method names, prompts and paths is never translated. The startup
language can be forced with `--lang en` or `DATASET_REVIEW_LANG=en`.

The first page is the working review feed. Its right-hand photo shows the result
of the selected detection method, not just the source image. A photograph's
active mask and boxes can be corrected in a per-photo editor, and the reviewed
photographs can be exported together with tobacco and weed masks. The second
page is the detection-method editor: it lists every way tobacco is detected for
the dataset and lets you add prompt or reference-box methods.

## Page 1 — review feed

![Detection variant dropdown](docs/variant-menu.png)

- A toolbar above the feed chooses one method for the whole dataset: the
  **СПОСОБ ДЛЯ ВСЕХ ФОТОГРАФИЙ** dropdown plus **Применить**. Applying writes the
  method to every photograph at once, refreshes the feed and switches the
  per-card dropdowns to the same method, because that is what each card now
  shows. The status line to the right of the button reports what was applied and
  to how many photographs.
- Photographs are stacked vertically, one card after another, in a naturally
  sorted continuous feed (2508 images from `data/tobacco_migrated/images` by
  default). The list is virtualised, so only the visible cards are laid out and
  only a small LRU window of decoded images is kept in memory.
- A scrollbar sits to the right of the feed. Its thumb tracks the visible window;
  dragging it, clicking the track, or using the wheel all scroll the list.
- The card's left panel shows the file name, a detection-method dropdown and the
  two mutually exclusive checkboxes **пиздато** and **хуево**.
- The dropdown lists the methods from `state/methods.json` and ends with
  `Исходная маска` (`original`) as the dataset baseline. The initial value is
  read from the active pseudo-label run's `tobacco_prompt_mode`; new methods
  added on the second page immediately become selectable here.
- Checking one box clears the other; checking the selected box again clears the
  verdict. Every change is written to disk immediately.
- When **СПОСОБ ДЛЯ ВСЕХ ФОТОГРАФИЙ** is `Исходная маска`, the second toolbar
  row shows the **weed** and **tabacco** checkboxes. They choose which classes
  of the dataset mask are painted on every baseline photo: weed only, tobacco
  only, both (default), or neither. Hiding tobacco also hides its boxes.
- **Отметить все «пиздато»** sets the good verdict for every photograph in one
  action and keeps the detection method already selected for each of them. When
  every photograph is already marked good, the same button turns into **Снять
  все отметки** and clears the verdicts instead.
- The third toolbar row controls the export: **Куда:** shows the destination,
  **Выбрать…** opens the native Windows folder dialog, the bar shows how many
  photographs are already written, and **Отмена** stops a running export. The
  path is remembered for the next launch; the last message and the final folder
  stay visible after the export finishes.

### Detection results on the right

Selecting a method applies it to that photograph and replaces the image with its
result overlay:

| Method | Overlay |
| --- | --- |
| text prompt | SAM 3 text prompt masks, tinted orange |
| reference box | SAM 3 masks encoded from the method's sample images and boxes |
| `Исходная маска` | the migrated dataset's three-class mask: tobacco orange, weed blue |

Every retained tobacco instance is framed with an orange box and carries its
detection confidence as a label above the box, `Confidence level: X%`. A box
close to the top edge keeps its label inside the photograph, and neighbouring
labels are lifted so they do not cover each other. The dataset baseline has no
detector score, so its boxes are labelled `Исходная маска` instead of a
percentage.

The badge in the top-left corner reports the applied method, the number of
retained tobacco instances and the best SAM 3 score. A method that finds nothing
shows **ничего не найдено** instead of silently looking broken. While the model
is loading or the result is being computed, the source photograph stays visible
with a status badge and the note **показано исходное фото**.

SAM 3 runs in a separate Python process (`.venv` in the repository root). The
checkpoint is loaded once and reused; inference is serialised on the GPU, so one
visible card at a time occupies the worker. Every result is cached under
`state/masks/<key>.png`, with a JSON side-car for the instance count, image size
and instance boxes. The cache key covers the method signature (prompt or sample
boxes), confidence, checkpoint identity and an overlay render version, so editing
a method automatically requests a new result and a change to the overlay look
never reuses an old PNG. Cached overlays are reused immediately after a restart.

The first request after launch loads the 3.4 GB `sam3.pt` checkpoint and can take
tens of seconds. Progress and Python tracebacks are written to
`state/sam3_worker.log`. If the worker fails, the card shows the first line of
the error and the log keeps the traceback.

The header shows the number of reviewed photographs, the verdict totals and the
overall progress. The footer shows the dataset path, the SAM 3 worker state and
the autosave targets.

### Editing the active mask and boxes

![Mask editor](docs/editor.png)

Every card whose current result has a pixel mask shows **Редактировать маску и
боксы**. The dataset baseline always has one; a SAM 3 card enables the button as
soon as its result is ready. The button opens a full-page editor for that one
photograph and that one detection method:

- **Кисть: табак** paints the tobacco class, **Кисть: weed** (for `Исходная
  маска`, whose mask has both classes) paints weed, **Ластик** erases, and
  **Боксы** switches to box editing. The brush size is changed with `−` / `+`.
  SAM 3 methods show only the tobacco brush because those masks have no weed
  class.
- In box mode, dragging inside a box moves it, dragging a corner resizes it,
  and dragging on empty space creates a new box. The box list on the left shows
  normalized coordinates and deletes individual boxes.
- **Сохранить** writes the class mask to `state/edits/<key>.png` and its boxes
  to `state/edits.json`. The record belongs to the method id and file name, so
  two different methods can have different corrections for the same photo.
- **← К фиду** leaves the editor without saving. **Удалить правку** (shown when
  a saved correction exists) removes it and reloads the method's own output.

A saved correction takes priority over the method output and over the cached
overlay: the card shows the edited mask, the edited boxes and a **ручная
правка** badge. Existing SAM 3 boxes keep their confidence values; boxes drawn
by hand show **Ручная правка** instead. Selecting another method on the card
shows that method normally, and selecting the edited one again restores the
correction. The generated edit overlay is cached under `state/edits/` and is
rebuilt when the edit is saved again.

When the page-1 class filter hides tobacco, an edited card shows only weed and
hides its boxes; hiding both classes leaves the plain photograph.

### Dataset export

**Выгрузить датасет** exports only the photographs marked **пиздато**. For every
such photograph it writes:

```
exports/export-<timestamp>/
├── images/<image>             # the source photograph
├── masks/tobacco/<image>      # active tobacco mask, 0/255
├── masks/weed/<image>         # weed mask taken from Исходная маска, 0/255
├── overlays/<image>           # tobacco orange + weed blue review overlay
├── manifest.json
└── manifest.csv
```

The tobacco mask is the active variation for that card at that moment: a saved
manual edit when one exists, otherwise the selected method's mask (SAM 3 or the
original tobacco class). The weed mask is always class 2 of the dataset's
`semantic_masks`, as for the original mask. `manifest.json` records the image,
method id/name, whether the tobacco mask was edited, image size, foreground
pixel counts and relative mask paths; `manifest.csv` has the same table.
Photographs that cannot produce a mask are listed in `errors` in the manifest
and do not stop the rest of the export. If a good photograph uses a SAM 3 method
that has not been computed yet, the export pauses on that card, lets the worker
finish it, and continues without blocking the window.

The destination is chosen with **Выбрать…** in the third toolbar row: a native
Windows folder dialog opens, and every run creates `export-<timestamp>` inside
that folder. The chosen root is remembered in `state/export_root.txt` for the
next launch; `DATASET_REVIEW_EXPORTS` and `--exports` take priority over it. The
default root is `dataset_review/exports`.

The current export contents, mask provenance and the missing box files are
documented in [docs/export-audit.md](docs/export-audit.md) (Russian).

While the export runs, the same row shows a progress bar with `written / total`
and a red **Отмена** button. Cancelling stops the job after the current
photograph, writes the files already produced and still creates the manifest
with `"cancelled": true`; its `images` count is the number that was actually
written. Nothing is deleted, so the partial folder can be inspected or removed
by hand.

## Page 2 — detection methods

![Detection methods](docs/page2.png)

The page is a list of the tobacco detection methods that exist in
`04_create_labels.ipynb`. On first launch the text prompt is seeded from the
active run config; reference-box methods start empty until you add sample
images and draw boxes.

| Method | Kind | Meaning |
| --- | --- | --- |
| prompt name (`tobacco plant`, `leaf`, `plant`, …) | `text` | SAM 3 receives the prompt text |
| `Reference box` | `reference_box` | one or more dataset images with a user-drawn box sample |

`Reference box` is not a fixed image and pixel box from the notebook.
**Настроить** opens an editor where you tick one or several dataset images,
pick a thumbnail, and drag a box over the tobacco plant. The box is stored
normalized (`x`, `y`, `width`, `height` in `0..=1`) with the image size, so the
same sample can be replayed at another resolution. **Очистить бокс** removes the
box; **+ Добавить изображения** opens the virtualised picker with file-name
search.

![Reference-box editor](docs/reference-editor.png)

**+ Добавить способ** opens a small form. Pick a prompt method (the name and
prompt text are editable; `tobacco`, `leaf`, `plant`, `tobacco plant` are one
click away) or a reference-box method, name it, and add it. New reference-box
methods open directly in the editor. Every change is persisted in
`state/methods.json`, and methods can be removed from the list.

![Add detection method](docs/add-method.png)

The top strip keeps the active run's settings read-only (mode, confidence,
resolution, weed prompt, checkpoint). A run whose `tobacco_prompt_mode` is the
removed `yolo_boxes` value shows `—` instead of a method that no longer exists.
The review summary remains at the bottom of the page.

## Data, configuration and state

Defaults are resolved relative to this package:

| Purpose | Default |
| --- | --- |
| Photographs | `../data/tobacco_migrated/images` |
| Run config | `../experiments/reproductions/tobacco-pseudolabels-1/config.json` |
| Review state | `state/reviews.json` (git-ignored) |
| Detection methods | `state/methods.json` (git-ignored) |
| Manual mask/box edits | `state/edits.json` (git-ignored) |
| Edit masks and overlays | `state/edits` (git-ignored) |
| Saved export root | `state/export_root.txt` (git-ignored) |
| Interface language | `state/language.txt` (git-ignored) |
| Dataset exports | `exports` (git-ignored) |
| Result overlays | `state/masks` (git-ignored) |
| SAM 3 worker log | `state/sam3_worker.log` (git-ignored) |
| SAM 3 checkpoint | `../weights/original/sam3.pt` |
| Python | `../.venv/Scripts/python.exe`, falling back to `python` |

Override them without touching the source:

```powershell
$env:DATASET_REVIEW_IMAGES = "E:\path\to\images"
$env:DATASET_REVIEW_CONFIG = "E:\path\to\config.json"
$env:DATASET_REVIEW_STATE  = "E:\path\to\reviews.json"
$env:DATASET_REVIEW_METHODS = "E:\path\to\methods.json"
$env:DATASET_REVIEW_MASKS = "E:\path\to\masks"
$env:DATASET_REVIEW_EDITS = "E:\path\to\edits.json"
$env:DATASET_REVIEW_EDIT_MASKS = "E:\path\to\edits"
$env:DATASET_REVIEW_EXPORTS = "E:\path\to\exports"
$env:DATASET_REVIEW_PYTHON = "E:\path\to\.venv\Scripts\python.exe"
$env:DATASET_REVIEW_DEFAULT_VARIANT = "original"
$env:DATASET_REVIEW_LANG = "en"

cargo run
```

or with command-line flags:

```powershell
cargo run -- --images E:\path\to\images --state E:\path\to\reviews.json
cargo run -- --methods E:\path\to\methods.json --masks E:\path\to\masks
cargo run -- --edits E:\path\to\edits.json --edit-masks E:\path\to\edits
cargo run -- --exports E:\path\to\exports
cargo run -- --python E:\path\to\.venv\Scripts\python.exe
cargo run -- --default-variant reference_box
cargo run -- --lang en
```

The review state is a small JSON document keyed by file name:

```json
{
  "version": 1,
  "dataset": "E:\\Lesha\\tobacco-article\\data\\tobacco_migrated\\images",
  "images": {
    "image_000001.png": { "variant": "text", "verdict": "good" }
  }
}
```

`verdict` is `"none"`, `"good"` or `"bad"`. Existing entries are preserved when
the app restarts; a malformed or missing file starts an empty store. Entries
that still reference the removed `yolo_boxes` variant are migrated to
`original`.

Manual corrections are a separate, versioned file keyed by a hash of method id
and image name. `updated` is the save time in Unix milliseconds and is part of
the generated overlay name, so a new save never shows the previous overlay:

```json
{
  "version": 1,
  "edits": {
    "150cb393f1dc83b4": {
      "mask": "150cb393f1dc83b4.png",
      "image_size": [480, 352],
      "boxes": [
        { "box_xywh": [0.2417, 0.4744, 0.4396, 0.5], "score": null }
      ],
      "updated": 1795968511481
    }
  }
}
```

The mask file is a grayscale class mask (0 background, 1 tobacco, 2 weed) under
`state/edits`. Deleting a record or its mask falls back to the method's own
result on the next frame.

The methods file is a versioned list; the app seeds the defaults from the run
config on first launch:

```json
{
  "version": 1,
  "methods": [
    {
      "id": "text",
      "name": "tobacco plant",
      "kind": "prompt",
      "prompt": "tobacco plant",
      "samples": []
    },
    {
      "id": "reference_box",
      "name": "Reference box",
      "kind": "reference_box",
      "prompt": null,
      "samples": [
        {
          "image": "image_000001.png",
          "image_size": [480, 352],
          "box_xywh": [0.27733338, 0.15454549, 0.32, 0.39272726]
        }
      ]
    }
  ]
}
```

`box_xywh` is normalized; `null` means the image was selected but no box has
been drawn yet. A missing or malformed file is re-seeded from the run config.
Legacy files that still contain a `yolo_boxes` method are sanitised on load: the
removed method is dropped and all other methods are preserved.

Each cached result also gets a side-car:

```json
{
  "instances": 2,
  "score": 0.953125,
  "image_size": [480, 352],
  "boxes": [
    { "box_xywh": [0.37916666, 0.72727275, 0.28541666, 0.27272728], "score": 0.953125 },
    { "box_xywh": [0.6666667, 0.67897725, 0.33333334, 0.32102272], "score": 0.91796875 }
  ]
}
```

`box_xywh` is normalized like the reference-box samples. `score` is `null` for
boxes taken from the dataset mask, and `instances` is `null` only for a baseline
overlay that had no components. Delete `state/masks` to force every method to be
recomputed.

Next to every `<key>.png` overlay the SAM 3 worker writes `<key>.mask.png`, a
255/0 binary tobacco mask. The mask editor and the dataset export read that file,
not the tinted PNG. The overlay render version is part of the cache key, so
overlays produced before masks existed are not reused.

## Build and run

Prerequisites are unchanged from the GPUI bootstrap: Rust 1.85+ with the MSVC
toolchain, Visual Studio 2022 C++ build tools, the Windows SDK and a D3D11 GPU.
SAM 3 inference additionally needs the repository's Python environment
(`.venv`) with `torch`, `sam3` and `Pillow`, plus an NVIDIA GPU with BF16 support.

```powershell
cargo run                 # target/debug/dataset_review.exe
cargo build --release     # target/release/dataset_review.exe
```

This checkout's sandbox cannot complete Schannel TLS handshakes, so plain
`cargo` cannot reach crates.io. The dependency cache lives outside the project
and a tiny local mirror serves the sparse index:

```powershell
# 1. start the mirror (plain HTTP on localhost, Python's OpenSSL talks upstream)
E:\Lesha\tobacco-article\.venv\Scripts\python.exe `
    E:\Lesha\tobacco-article\local\gpui-bootstrap\crates_mirror.py 8787

# 2. point cargo at the cache/mirror and build
$env:CARGO_HOME = "E:\Lesha\tobacco-article\local\gpui-bootstrap\cargo-home"
$env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH"
cargo run
```

The crates are already cached, so `cargo build` also works without the mirror.
Release builds additionally need `fxc.exe` from the Windows SDK because the
HLSL shaders are precompiled.

## Code layout

```
dataset_review/
├── Cargo.toml
├── docs/                 # screenshots
├── exports/              # dataset exports (git-ignored)
├── python/
│   └── sam3_worker.py    # line-delimited JSON SAM 3 worker + overlay/mask writer
├── state/                # local review, methods, edits and result cache (git-ignored)
└── src/
    ├── main.rs           # window and application entry point
    ├── app.rs            # two-page shell, feed, mask editor, export and methods editor
    ├── dataset.rs        # image scan, state, run config, detection methods
    ├── edits.rs          # manual edit store, class masks and overlay cache
    ├── export.rs         # dataset export directories and manifests
    ├── folder_picker.rs  # native Windows folder dialog for the export root
    ├── i18n.rs           # Russian/English interface strings and language choice
    ├── results.rs        # result keys, overlays, worker client, cache
    └── theme.rs          # colours
```

`dataset.rs`, `edits.rs`, `export.rs` and `results.rs` are UI-independent and
covered by unit tests for natural ordering, image filtering, state round-trips,
verdict clearing, method seeding, legacy YOLO migration, reference-box
persistence, result-key stability, metadata round-trips, applying one variant to
every photo, marking every photo good, worker responses with instance boxes,
original-mask overlays with component boxes, class visibility, edit round-trips
and the export manifest.

## Verified here

| Check | Result |
| --- | --- |
| `cargo build --offline` | OK |
| `cargo build --release --offline` | OK |
| `cargo test --offline` | 28 tests pass |
| `cargo clippy --offline --all-targets` | no warnings from the app |
| RU/EN switch, startup language from `--lang`/`DATASET_REVIEW_LANG`, saved in `state/language.txt` | language/plural unit tests pass; visual switch not re-captured |
| Feed renders 2508 photos, wheel scrolling and lazy image loading | OK |
| Scrollbar thumb follows the feed; track click and drag scroll the list | OK |
| Dropdown opens over a card and outside click closes it | OK |
| Variant and verdict changes appear in `state/reviews.json` | OK |
| **Применить** writes the method to every photograph and keeps verdicts | OK (`variant_applies_to_every_photo_and_keeps_verdicts`) |
| Detected tobacco is tinted orange and framed by boxes with `Confidence level: X%` | OK |
| Methods are seeded in `state/methods.json` and new methods persist | OK |
| New methods appear in the page-1 dropdown | OK |
| Reference-box editor selects images, draws a box, and persists normalized coordinates | OK |
| Verdicts are mutually exclusive and can be cleared | OK |
| **weed** / **tabacco** checkboxes show both classes, one class or neither | OK |
| **Отметить все «пиздато»** writes the good verdict for all 2508 photos and keeps variants | OK (`verdict_applies_to_every_photo_and_keeps_variants`) |
| Mask editor paints tobacco/weed, erases, adds and deletes boxes | OK |
| Saved edit appears on the card with a **ручная правка** badge and survives a restart | OK |
| SAM 3 writes `<key>.mask.png` and the editor opens it | OK |
| Export writes only good photos, edited tobacco and original weed masks, and both manifests | OK (3-photo run) |
| Second page reads the pseudo-label run config | OK |
| Reference-box method runs SAM 3 and draws a 4-instance overlay (best score 0.95) | OK |
| Real SAM 3 run returns one box and score per instance in the side-car | OK |
| Text-prompt method runs SAM 3 and reports zero retained masks at confidence 0.70 on `image_000001.png` | OK |
| Cached overlays are reused after a restart | OK |
| Worker failure is shown on the card and logged with a traceback | OK |
| Page 2 lists only prompt and reference-box methods | OK |

Environment: `rustc 1.100.1`, `gpui 0.2.2`, Windows 11 (26100), MSVC 14.44,
Windows SDK 10.0.26100.0, D3D11, NVIDIA GeForce RTX 4060, 2048×1152 at 125%
scaling. Screenshots were taken on this machine; GPUI 0.2 positions a centred
window using logical display coordinates, so `main.rs` opens the window at an
explicit origin.

## Notes

- SAM 3 results are review material, not ground truth. The text prompt can
  legitimately return no masks at the run confidence; the app displays that
  result explicitly instead of substituting another mask.
- `Confidence level: X%` is the SAM 3 score of that one instance, not a
  calibrated probability. Boxes of the dataset mask have no detector score and
  are labelled `Исходная маска`.
- The overlay render version is part of the cache key. Changing the mask colour
  or the drawn annotations therefore leaves the previous PNGs unused under
  `state/masks`; they can be deleted to reclaim space.
- Inference is serialised through one Python process. Running several cards at
  once would compete for the same GPU, so the feed starts the next visible
  request only after the previous one finishes.
- The worker uses SAM 3 internals for reference-box transfer, exactly as
  notebooks 04 and 06 do. That path is experimental and version-sensitive.
- `reference_box` boxes are normalized samples for SAM 3 prompting; they are not
  ground-truth annotations and are not evaluated by this app.
- Manual mask/box edits are review material as well. They are stored per method
  and photograph, they override the method output on the card and in the export,
  and they are not written back into `semantic_masks` or the pseudo-label run.
- In an exported overlay tobacco is painted over weed where the two masks
  overlap. The two binary mask directories stay independent, so the weed file is
  still exactly class 2 of the dataset mask.
- The result cache is local PNG/JSON data and can be deleted at any time.
- No installer is produced; the app is a single `dataset_review.exe`, but it
  needs the Python environment for non-baseline methods.
