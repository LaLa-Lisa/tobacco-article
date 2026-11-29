# hello_world (GPUI)

A minimal [GPUI](https://gpui.rs) desktop application: it opens one window that
says "Hello, World!" and draws a few colored squares, so a screenshot is enough
to confirm that text shaping and the GPU renderer both work.

Based on the upstream example shipped with the `gpui` crate
(`examples/hello_world.rs`), pinned to `gpui = "0.2"` (0.2.2 as of this writing).

![The hello_world window](docs/screenshot.png)

## Layout

```
hello_world/
├── Cargo.toml        # single dependency: gpui 0.2
├── Cargo.lock        # pinned dependency graph
├── .gitignore        # ignores target/
└── src/main.rs       # the whole app
```

## Prerequisites

- Rust 1.85+ (tested with `rustc 1.100.1`, MSVC toolchain) with the
  `x86_64-pc-windows-msvc` target.
- Visual Studio 2022 Build Tools with the "Desktop development with C++"
  workload (provides `link.exe`), plus a Windows 10/11 SDK (provides `rc.exe`).
- A D3D11-capable GPU/driver. Debug builds compile the HLSL shaders at runtime
  through `d3dcompiler_47.dll`, which ships with Windows.

## Build and run

The usual commands work from this directory:

```powershell
cargo run
cargo build --release
```

### Cargo home used in this workspace

This checkout's sandbox could not complete Schannel TLS handshakes, so plain
`cargo` could not reach crates.io. To build offline-from-upstream, the
dependency cache lives outside the project and a tiny local mirror serves the
sparse index:

```powershell
# 1. start the mirror (plain HTTP on localhost, Python's OpenSSL talks upstream)
E:\Lesha\tobacco-article\.venv\Scripts\python.exe `
    E:\Lesha\tobacco-article\local\gpui-bootstrap\crates_mirror.py 8787

# 2. point cargo at the cache/mirror and build
$env:CARGO_HOME = "E:\Lesha\tobacco-article\local\gpui-bootstrap\cargo-home"
$env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH"
cargo run
```

`local/` is git-ignored, so neither the mirror nor the downloaded crates end up
in the repository. Once the machine's TLS stack (or a normal cargo install) is
usable, the project is a plain cargo package and needs none of this.

## App structure

- `HelloWorld` holds the shared string; its `Render` impl builds one `div` tree.
- `Application::new().run` opens the window with `WindowOptions` and activates
  it. The window is 520x320, centered on the primary display and resizable.

## Verified here

| Check | Result |
| --- | --- |
| `cargo build` (debug) | OK, 1m05s |
| `cargo build --release` | OK, 1m33s (compiles HLSL with `fxc.exe`) |
| `cargo clippy --all-targets` | no warnings |
| `cargo fmt` | no changes |
| `target/debug/hello_world.exe` | window opens, text + shapes render |
| `target/release/hello_world.exe` | window opens, text + shapes render |

Environment: `rustc 1.100.1`, `gpui 0.2.2`, Windows 11 (26100), MSVC 14.44,
Windows SDK 10.0.26100.0, D3D11.

## Notes

Release builds embed the precompiled HLSL shaders, so `cargo build --release`
additionally requires `fxc.exe` from the Windows SDK at build time. Debug builds
compile the same shaders at startup through `d3dcompiler_47.dll`.
