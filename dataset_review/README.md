# dataset_review (GPUI)

Two-page desktop prototype for checking how tobacco was detected and segmented
on each photograph of the dataset.

![Review feed: photo, file name, detection variant, verdict](docs/page1.png)

The first page is the working review feed. The screenshot shows the feed after
one photograph was reviewed; a fresh launch starts with no verdicts. The second
page is reserved for the conditions editor, which is specified next; for now it
shows the active run's settings and a summary of the review.

## Page 1 — review feed

![Detection variant dropdown](docs/variant-menu.png)

- Photographs are stacked vertically, one card after another, in a naturally
  sorted continuous feed (2508 images from `data/tobacco_migrated/images` by
  default). The list is virtualised, so only the visible cards are laid out and
  only a small LRU window of decoded images is kept in memory.
- The card's left panel shows the file name, a detection-variant dropdown and
  the two mutually exclusive checkboxes **пиздато** and **хуево**.
- The dropdown offers the four annotation variants used in this project:
  `YOLO-боксы` (`yolo_boxes`), `Reference box` (`reference_box`),
  `Текстовый промпт` (`text`) and `Исходная маска` (`original`). The initial
  value is read from the active pseudo-label run's `tobacco_prompt_mode`.
- Checking one box clears the other; checking the selected box again clears the
  verdict. Every change is written to disk immediately.

The header shows the number of reviewed photographs, the verdict totals and the
overall progress. The footer shows the dataset path and the autosave target.

## Page 2 — conditions

![Conditions page](docs/page2.png)

This is a placeholder for the second screen. In addition to a short note about
the future editor, it shows the current run's settings read-only (prompt mode,
confidence, resolution, weed prompt, checkpoint) and the review summary by
variant. The actual condition editor will be built once its behaviour is
specified.

## Data, configuration and state

Defaults are resolved relative to this package:

| Purpose | Default |
| --- | --- |
| Photographs | `../data/tobacco_migrated/images` |
| Run config | `../experiments/reproductions/tobacco-pseudolabels-1/config.json` |
| Review state | `state/reviews.json` (git-ignored) |

Override them without touching the source:

```powershell
$env:DATASET_REVIEW_IMAGES = "E:\path\to\images"
$env:DATASET_REVIEW_CONFIG = "E:\path\to\config.json"
$env:DATASET_REVIEW_STATE  = "E:\path\to\reviews.json"
$env:DATASET_REVIEW_DEFAULT_VARIANT = "text"

cargo run
```

or with command-line flags:

```powershell
cargo run -- --images E:\path\to\images --state E:\path\to\reviews.json
cargo run -- --default-variant reference_box
```

The state file is a small JSON document keyed by file name:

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
├── state/                # local review state (git-ignored)
└── src/
    ├── main.rs           # window and application entry point
    ├── app.rs            # two-page shell, feed, cards, dropdown, LRU cache
    ├── dataset.rs        # image scan, natural sort, state, run config
    └── theme.rs          # colours
```

`dataset.rs` is UI-independent and covered by unit tests for natural ordering,
image filtering, state round-trips and verdict clearing.

## Verified here

| Check | Result |
| --- | --- |
| `cargo build --offline` | OK |
| `cargo test --offline` | 4 tests pass |
| `cargo clippy --offline --all-targets` | no warnings from the app |
| Feed renders 2508 photos, wheel scrolling and lazy image loading | OK |
| Dropdown opens over a card and outside click closes it | OK |
| Variant and verdict changes appear in `state/reviews.json` | OK |
| Verdicts are mutually exclusive and can be cleared | OK |
| Second page reads the pseudo-label run config | OK |

Environment: `rustc 1.100.1`, `gpui 0.2.2`, Windows 11 (26100), MSVC 14.44,
Windows SDK 10.0.26100.0, D3D11, 2048×1152 at 125% scaling. Screenshots were
taken on this machine; GPUI 0.2 positions a centred window using logical display
coordinates, so `main.rs` opens the window at an explicit origin.

## Notes

- The feed deliberately shows the photograph only; mask overlays and the
  conditions editor are the next screen's scope.
- Review state is local and is not a versioned annotation format. The JSON is
  meant to be easy to inspect and convert once the second page's schema is
  fixed.
- No installer is produced; the app is a single `dataset_review.exe`.
