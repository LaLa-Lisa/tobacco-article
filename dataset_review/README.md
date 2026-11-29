# dataset_review (GPUI)

Two-page desktop prototype for checking how tobacco was detected and segmented
on each photograph of the dataset.

![Review feed](docs/page1.png)

The first page is the working review feed. Its right-hand photo shows the result
of the selected detection method, not just the source image. The second page is
the detection-method editor: it lists every way tobacco is detected for the
dataset and lets you add prompt or reference-box methods.

## Page 1 — review feed

![Detection variant dropdown](docs/variant-menu.png)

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

### Detection results on the right

Selecting a method applies it to that photograph and replaces the image with its
result overlay:

| Method | Overlay |
| --- | --- |
| text prompt | SAM 3 text prompt masks, tinted green |
| reference box | SAM 3 masks encoded from the method's sample images and boxes |
| `Исходная маска` | the migrated dataset's three-class mask: tobacco green, weed blue |

The badge in the top-left corner reports the applied method, the number of
retained tobacco instances and the best SAM 3 score. A method that finds nothing
shows **ничего не найдено** instead of silently looking broken. While the model
is loading or the result is being computed, the source photograph stays visible
with a status badge and the note **показано исходное фото**.

SAM 3 runs in a separate Python process (`.venv` in the repository root). The
checkpoint is loaded once and reused; inference is serialised on the GPU, so one
visible card at a time occupies the worker. Every result is cached under
`state/masks/<key>.png`, with a small JSON side-car for the instance count. The
cache key covers the method signature (prompt or sample boxes), confidence and
checkpoint identity, so editing a method automatically requests a new result.
Cached overlays are reused immediately after a restart.

The first request after launch loads the 3.4 GB `sam3.pt` checkpoint and can take
tens of seconds. Progress and Python tracebacks are written to
`state/sam3_worker.log`. If the worker fails, the card shows the first line of
the error and the log keeps the traceback.

The header shows the number of reviewed photographs, the verdict totals and the
overall progress. The footer shows the dataset path, the SAM 3 worker state and
the autosave targets.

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
$env:DATASET_REVIEW_PYTHON = "E:\path\to\.venv\Scripts\python.exe"
$env:DATASET_REVIEW_DEFAULT_VARIANT = "original"

cargo run
```

or with command-line flags:

```powershell
cargo run -- --images E:\path\to\images --state E:\path\to\reviews.json
cargo run -- --methods E:\path\to\methods.json --masks E:\path\to\masks
cargo run -- --python E:\path\to\.venv\Scripts\python.exe
cargo run -- --default-variant reference_box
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
  "instances": 4,
  "score": 0.953125
}
```

`null` instances mean the overlay is the dataset baseline rather than a SAM 3
result. Delete `state/masks` to force every method to be recomputed.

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
├── python/
│   └── sam3_worker.py    # line-delimited JSON SAM 3 worker + overlay writer
├── state/                # local review, methods and result cache (git-ignored)
└── src/
    ├── main.rs           # window and application entry point
    ├── app.rs            # two-page shell, feed, result badges, methods editor
    ├── dataset.rs        # image scan, state, run config, detection methods
    ├── results.rs        # result keys, local overlays, worker client, cache
    └── theme.rs          # colours
```

`dataset.rs` and `results.rs` are UI-independent and covered by unit tests for
natural ordering, image filtering, state round-trips, verdict clearing, method
seeding, legacy YOLO migration, reference-box persistence, result-key
stability, metadata round-trips and original-mask overlays.

## Verified here

| Check | Result |
| --- | --- |
| `cargo build --offline` | OK |
| `cargo build --release --offline` | OK |
| `cargo test --offline` | 14 tests pass |
| `cargo clippy --offline --all-targets` | no warnings from the app |
| Feed renders 2508 photos, wheel scrolling and lazy image loading | OK |
| Scrollbar thumb follows the feed; track click and drag scroll the list | OK |
| Dropdown opens over a card and outside click closes it | OK |
| Variant and verdict changes appear in `state/reviews.json` | OK |
| Methods are seeded in `state/methods.json` and new methods persist | OK |
| New methods appear in the page-1 dropdown | OK |
| Reference-box editor selects images, draws a box, and persists normalized coordinates | OK |
| Verdicts are mutually exclusive and can be cleared | OK |
| Second page reads the pseudo-label run config | OK |
| Reference-box method runs SAM 3 and draws a 4-instance overlay (best score 0.95) | OK |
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
- Inference is serialised through one Python process. Running several cards at
  once would compete for the same GPU, so the feed starts the next visible
  request only after the previous one finishes.
- The worker uses SAM 3 internals for reference-box transfer, exactly as
  notebooks 04 and 06 do. That path is experimental and version-sensitive.
- `reference_box` boxes are normalized samples for SAM 3 prompting; they are not
  ground-truth annotations and are not evaluated by this app.
- The result cache is local PNG/JSON data and can be deleted at any time.
- No installer is produced; the app is a single `dataset_review.exe`, but it
  needs the Python environment for non-baseline methods.
