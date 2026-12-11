# iPhone 8 Simulator for macOS (`iPhone10,1` / `D20AP` / Apple A11 ARM64)

A Rust AArch64 (`ARMv8.2-A`) user-mode CPU interpreter, 64-bit Darwin (`arm64`) compatibility runtime, and native macOS desktop app (`iPhone8.app`) that emulates an **iPhone 8 (`iPhone10,1` / `D20AP` / Apple A11 Bionic `t8015`, 6 cores, 2 GB RAM, 16 KiB pages, `750×1334` Retina HD)** running iOS 11.4.1 (`15G77`) userland binaries on macOS.

## Architecture

- **`crates/a64cpu`**: Rust AArch64 (`ARMv8.2-A` + LSE atomics + scalar FP / core NEON) user-mode interpreter, 64-bit sparse 16 KiB software page table with lazy file-backed copy-on-write mapping for `dyld_shared_cache_arm64`, and an Apple Silicon native hardware differential test suite (`tests/hw_diff.rs`).
- **`crates/darwin64`**: Authentic iPhone 8 hardware/OS persona (`hw.machine = iPhone10,1`, `hw.model = D20AP`, `hw.cpufamily = 0xe0dad41c`, 64-bit Darwin CommPage at `0x0000_000f_ffff_c000`), Mach-O 64 + `/usr/lib/dyld` + `dyld_shared_cache_arm64` loader, and `svc #0x80` (`X16`) BSD syscall / Mach trap dispatcher.
- **`crates/ipsw64`**: Official Apple iPhone 8 iOS 11.4.1 (`15G77`) IPSW inspector and unencrypted APFS RootFS extractor (`hdiutil` + `rsync`).
- **`guest/iphone8_ui.c`**: Freestanding `arm64-apple-ios11.0` Mach-O guest UI that queries the emulated iPhone 8 kernel via `svc #0x80` (`sysctlbyname`, `open`/`read` on `15G77` RootFS) and drives the `375×667` interactive iOS 11 interface inside `a64cpu`.
- **`macos/`**: Native macOS `iPhone8.app` (Space Gray 4.7" iPhone 8 chassis + Touch ID Home button, built with `swiftc` + Command Line Tools, no full `Xcode.app` required).

## Build & Test

```bash
export PATH="$HOME/.cargo/bin:/opt/homebrew/bin:$PATH"
make test       # Runs a64cpu (including Apple Silicon hardware differential tests) & darwin64 tests
make macos-app  # Builds and signs build/dist/iPhone8.app
open build/dist/iPhone8.app
```
