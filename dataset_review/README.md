# dataset_review (GPUI)

This directory is the project root: a Rust cargo package whose starting point is
a minimal [GPUI](https://gpui.rs) hello-world window. It opens one window that
says "Hello, World!" and draws a few colored squares, which is enough to prove
that text shaping and the GPU renderer both work before real UI is built on top.

Based on the upstream example shipped with the `gpui` crate
(`examples/hello_world.rs`), pinned to `gpui = "0.2"` (0.2.2 as of this writing).

![The hello-world window](docs/screenshot.png)

## Layout

```
dataset_review/
├── Cargo.toml        # package `dataset_review`, single dependency: gpui 0.2
├── Cargo.lock        # pinned dependency graph
├── .gitignore        # ignores target/
├── README.md
├── docs/
│   └── screenshot.png
└── src/
    └── main.rs       # the hello-world start point
```

The crate was moved here from the earlier `dataset_review/hello_world/` scratch
folder, so this package is now the app; `hello_world` remains only as the name of
the starting window/example idea.

## Prerequisites

- Rust 1.85+ (tested with `rustc 1.100.1`, MSVC toolchain) with the
  `x86_64-pc-windows-msvc` target.
- Visual Studio 2022 Build Tools with the "Desktop development with C++"
  workload (provides `link.exe`), plus a Windows 10/11 SDK (provides `rc.exe`).
- A D3D11-capable GPU/driver. Debug builds compile the HLSL shaders at runtime
  through `d3dcompiler_47.dll`, which ships with Windows.

## Build and run

From this directory:

```powershell
cargo run                 # target/debug/dataset_review.exe
cargo build --release     # target/release/dataset_review.exe
```

### Cargo home used in this workspace

This checkout's sandbox cannot complete Schannel TLS handshakes, so plain `cargo`
cannot reach crates.io. The dependency cache lives outside the project and a
tiny local mirror serves the sparse index:

```powershell
# 1. start the mirror (plain HTTP on localhost, Python's OpenSSL talks upstream)
E:\Lesha\tobacco-article\.venv\Scripts\python.exe `
    E:\Lesha\tobacco-article\local\gpui-bootstrap\crates_mirror.py 8787

# 2. point cargo at the cache/mirror and build
$env:CARGO_HOME = "E:\Lesha\tobacco-article\local\gpui-bootstrap\cargo-home"
$env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH"
cargo run
```

`local/` is git-ignored, so neither the mirror nor the downloaded crates end up in
the repository. The crates are already cached, so `cargo build` also works
without the mirror running. Once the machine's TLS stack works, this is a plain
cargo package and none of the above is needed.

## App structure

- `HelloWorld` holds the shared string; its `Render` impl builds one `div` tree —
  this is the place to grow the real UI.
- `Application::new().run` opens the window with `WindowOptions` and activates it.
  The window is 520x320, centered on the primary display and resizable.
- Window title: "Hello, GPUI"; app content: centered text, a subtitle and four
  colored squares.

## Verified here

| Check | Result |
| --- | --- |
| `cargo build` | OK (1m05s clean, 3.8s after the move) |
| `cargo build --release` | OK (1m33s clean, 2.0s after the move) |
| `cargo clippy --all-targets` | no warnings |
| `cargo fmt` | no changes |
| `target/debug/dataset_review.exe` | window opens, text + shapes render |
| `target/release/dataset_review.exe` | window opens, text + shapes render |

Environment: `rustc 1.100.1`, `gpui 0.2.2`, Windows 11 (26100), MSVC 14.44,
Windows SDK 10.0.26100.0, D3D11.

## Notes

Release builds embed the precompiled HLSL shaders, so `cargo build --release`
additionally requires `fxc.exe` from the Windows SDK at build time. Debug builds
compile the same shaders at startup through `d3dcompiler_47.dll`.
