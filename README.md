# SampleBench Nord Reader (`.npno` / `.nsmp4`)

Read-only WebAssembly (`sb_v1`) extension for **SampleBench** that loads **Nord Piano Library (`.npno`)** and **Nord Sample 4 (`.nsmp4`)** files directly into SampleBench's unified `SampleBank` IR (`schema_version = 1`).

## Features

- **Nord Piano Library (`.npno`)**
  - Supports `CBIN` v1 (`CNSP` v6, IEEE CRC-32 verification) and legacy `CBIN` v0 (CRC-16/CCITT-FALSE trailer, `floor × 5` scaling).
  - Full binomial predictive audio decoder (orders `0..4`, `1..16` bits, LSB-first `u16be` bitstream) with strict 64-frame inter-block overlap verification and `i16` range checking.
  - Mono and canonical 2-channel planar stereo output (`44.1 kHz`, 16-bit source).
  - Velocity split derivation per `(root_key, flags)` group using the Nord `npnoVelocityRanges` ceiling-midpoint logarithmic curve.
  - Maps `flags = 0` (`Attack`), `flags = 1` (`Pedal`, when present), and `flags = 2` (`Release`, when present) as separate `Layer`s inside the same `Instrument`.
  - Maps post-loop decay (`+0x2E`, Q1.23) and `loop_start` to per-zone `Articulation.amp_envelope` (`hold_secs` + `decay_secs` RT60).

- **Nord Sample 4 (`.nsmp4`)**
  - Supports `CBIN` v1 + `NSMP` v4 (`file_version / 100 == 4`) with IEEE CRC-32 verification.
  - Parses `hdr` (v11), `map` (v21), and `stk` (v11) chunks while safely skipping auxiliary chunks (`cat`, `sty`, `meta`).
  - Full v4 binomial predictive audio decoder (orders `0..4`, `bit_width = 0` or `2..16`, MSB-first per-channel `u32be` bitstream, continuous inter-block predictor history).
  - Preserves nominal per-sample sample rates, block-aligned forward loops, instrument/note tuning, and combined instrument/note/sample gains without clipping PCM.

- **WASM Sandbox & Memory Efficiency**
  - Pure Rust with **zero external crate dependencies**.
  - Streams input files via `sb_host::read_target_file` and pre-allocates the exact planar `f32` PCM buffer to stay within SampleBench's 1 GiB WASM memory ceiling even on large `.npno` pianos.

## Prerequisites

- Rust toolchain (`rustc` / `cargo`)
- `wasm32-unknown-unknown` target installed (`rustup target add wasm32-unknown-unknown` or distro package such as `rust-wasm`)

## Build & Test

Run the native unit and integration test suite + linter:

```bash
cargo test
cargo clippy --all-targets -- -D warnings
```

Build the release WebAssembly module (`dist/nord_reader.wasm`):

```bash
./scripts/build.sh
```

## Installation in SampleBench

Copy `extension.toml` and `dist/nord_reader.wasm` into a subfolder of SampleBench's user extensions directory:

- **Linux:** `~/.config/samplebench/extensions/nord_reader/`
- **macOS:** `~/Library/Application Support/samplebench/extensions/nord_reader/`
- **Windows:** `%APPDATA%\samplebench\extensions\nord_reader\`

Example on Linux:

```bash
mkdir -p ~/.config/samplebench/extensions/nord_reader/dist
cp extension.toml ~/.config/samplebench/extensions/nord_reader/
cp dist/nord_reader.wasm ~/.config/samplebench/extensions/nord_reader/dist/
```

Then open **SampleBench**, go to **`Settings → Extensions…`**, and click **Reload**. Both `.npno` and `.nsmp4` will appear automatically in the Explorer filter and Open dialogs.

## Project Structure

```text
.
├── Cargo.toml            # Crate configuration (cdylib + rlib, zero deps)
├── extension.toml        # SampleBench extension manifest (sb_v1)
├── scripts/
│   └── build.sh          # Compiles wasm32-unknown-unknown release to dist/nord_reader.wasm
├── src/
│   ├── lib.rs            # CBIN auto-dispatch and WASM ABI (sb_alloc/sb_dealloc/sb_read)
│   ├── reader.rs         # ByteSource streaming abstraction and endian helpers
│   ├── checksum.rs       # Streaming CRC-32 IEEE and CRC-16/CCITT-FALSE
│   ├── ir.rs             # SampleBench BankInterchange v1 model, validator, JSON serializer
│   ├── npno.rs           # Nord Piano (.npno) parser, codec, and IR mapper
│   └── nsmp4.rs          # Nord Sample 4 (.nsmp4) parser, codec, and IR mapper
└── tests/
    └── nord_formats.rs   # Synthetic integration tests for NPNO and NSMP4
```
