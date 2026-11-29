# dataset_review (GPUI)

Two-page desktop prototype for checking how tobacco was detected and segmented
on each photograph of the dataset.

![Review feed: photo, file name, detection variant, verdict](docs/page1.png)

The first page is the working review feed. The second page is the detection-method
editor: it lists every way tobacco is detected for the dataset and lets you add
prompt or reference-box methods. The reference-box method now selects dataset
images and records a hand-drawn sample box on each one.

## Page 1 — review feed

![Detection variant dropdown](docs/variant-menu.png)

- Photographs are stacked vertically, one card after another, in a naturally
  sorted continuous feed (2508 images from `data/tobacco_migrated/images` by
  default). The list is virtualised, so only the visible cards are laid out and
  only a small LRU window of decoded images is kept in memory.
- A scrollbar sits to the right of the feed. Its thumb tracks the visible window;
  dragging it, clicking the track, or using the wheel all scroll the list. The
  scrollbar is an ordinary GPUI element because gpui 0.2 has no built-in widget.
- The card's left panel shows the file name, a detection-variant dropdown and
  the two mutually exclusive checkboxes **пиздато** and **хуево**.
- The dropdown lists the methods from `state/methods.json` and ends with
  `Исходная маска` (`original`) as the dataset baseline. The initial value is
  read from the active pseudo-label run's `tobacco_prompt_mode`; new methods
  added on the second page immediately become selectable here.
- Checking one box clears the other; checking the selected box again clears the
  verdict. Every change is written to disk immediately.

The header shows the number of reviewed photographs, the verdict totals and the
overall progress. The footer shows the dataset path and the autosave targets.

## Page 2 — detection methods

![Detection methods](docs/page2.png)

The page is a list of the tobacco detection methods that exist in
`04_create_labels.ipynb`, seeded from the active run config:

| Method | Kind | Meaning |
| --- | --- | --- |
| prompt name (`tobacco plant`, `leaf`, `plant`, …) | `text` | SAM 3 receives the prompt text |
| `Reference box` | `reference_box` | one or more dataset images with a user-drawn box sample |
| `YOLO-боксы` | `yolo_boxes` | automatic reference boxes sampled from `data/tobacco_yolo` |

`Reference box` is no longer a fixed image and pixel box from the notebook.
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
resolution, weed prompt, checkpoint). The review summary remains at the bottom
of the page.

## Data, configuration and state

Defaults are resolved relative to this package:

| Purpose | Default |
| --- | --- |
| Photographs | `../data/tobacco_migrated/images` |
| Run config | `../experiments/reproductions/tobacco-pseudolabels-1/config.json` |
| Review state | `state/reviews.json` (git-ignored) |
| Detection methods | `state/methods.json` (git-ignored) |

Override them without touching the source:

```powershell
$env:DATASET_REVIEW_IMAGES = "E:\path\to\images"
$env:DATASET_REVIEW_CONFIG = "E:\path\to\config.json"
$env:DATASET_REVIEW_STATE  = "E:\path\to\reviews.json"
$env:DATASET_REVIEW_METHODS = "E:\path\to\methods.json"
$env:DATASET_REVIEW_DEFAULT_VARIANT = "text"

cargo run
```

or with command-line flags:

```powershell
cargo run -- --images E:\path\to\images --state E:\path\to\reviews.json
cargo run -- --methods E:\path\to\methods.json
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
the app restarts; a malformed or missing file starts an empty store.

The methods file is a versioned list; the app seeds the three defaults from the
run config on first launch:

```json
{
  "version": 1,
  "methods": [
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
      ],
      "yolo": null
    }
  ]
}
```

`box_xywh` is normalized; `null` means the image was selected but no box has
been drawn yet. A missing or malformed file is re-seeded from the run config.

## Build and run

Prerequisites are unchanged from the GPUI bootstrap: Rust 1.85+ with the MSVC
toolchain, Visual Studio 2022 C++ build tools, the Windows SDK and a D3D11 GPU.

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
├── state/                # local review and methods state (git-ignored)
└── src/
    ├── main.rs           # window and application entry point
    ├── app.rs            # two-page shell, feed, scrollbar, methods editor
    ├── dataset.rs        # image scan, state, run config, detection methods
    └── theme.rs          # colours
```

`dataset.rs` is UI-independent and covered by unit tests for natural ordering,
image filtering, state round-trips, verdict clearing, method seeding and
reference-box persistence.

## Verified here

| Check | Result |
| --- | --- |
| `cargo build --offline` | OK |
| `cargo build --release --offline` | OK |
| `cargo test --offline` | 8 tests pass |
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

Environment: `rustc 1.100.1`, `gpui 0.2.2`, Windows 11 (26100), MSVC 14.44,
Windows SDK 10.0.26100.0, D3D11, 2048×1152 at 125% scaling. Screenshots were
taken on this machine; GPUI 0.2 positions a centred window using logical display
coordinates, so `main.rs` opens the window at an explicit origin.

## Notes

- The feed deliberately shows the photograph only; mask overlays and running the
  selected method are outside this prototype's scope. The second page edits the
  method definitions that a later labeling step can consume.
- Review and method state are local and are not versioned annotation formats.
  The JSON files are meant to be easy to inspect and convert once the label
  schema is fixed.
- `reference_box` boxes are normalized samples for SAM 3 prompting; they are not
  ground-truth annotations and are not evaluated by this app.
- No installer is produced; the app is a single `dataset_review.exe`.
