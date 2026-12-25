# AGENTS.md — Development Guide for AI Agents

Guidance for coding agents working in `samplebench_ext_nord_reader`.

## Scope & Mission

This repository implements a **read-only** SampleBench WebAssembly extension (`sb_v1`, IR `schema_version = 1`) for reading Nord Piano Library (`.npno`) and Nord Sample 2/3/4 (`.nsmp`, `.nsmp3`, `.nsmp4`) files.

## Architecture & Module Map

- `src/lib.rs` — Format auto-dispatch (`CBIN` + `npno`/`nsmp`) and `#[cfg(target_arch = "wasm32")]` ABI bindings (`sb_host` imports + `sb_alloc`, `sb_dealloc`, `sb_read` exports).
- `src/reader.rs` — `ByteSource` trait abstracting random-access reads (`HostFileSource` in WASM, `SliceSource` in native tests) and endian/string helpers.
- `src/checksum.rs` — Streaming (64 KiB chunk) CRC-32 IEEE and CRC-16/CCITT-FALSE.
- `src/ir.rs` — `BankOutput` (`BankInterchange` v1), invariant checks matching `sb_core::SampleBank::validate()`, zero-dependency JSON serializer, and zero-copy little-endian `f32` planar PCM view.
- `src/npno.rs` — `.npno` container (v1 + legacy v0), `CNSP` metadata, record table (`0x76` bytes), LSB-first binomial predictor codec with 64-frame overlap validation, `npno_velocity_ranges()`, and IR builder.
- `src/nsmp4.rs` — `.nsmp` v2 (`CBIN` v0 + `NWS` 24-bit, `map` v9, `stk` v8), `.nsmp3` (`CBIN` v0/CRC-16 and `CBIN` v1/CRC-32 + `NSMP` v3, `map` v12/v14, `stk` v10/v11), and `.nsmp4` (`CBIN` v1 + `NSMP` v4, `map` v21, `stk` v11) parsers, MSB-first binomial predictor codecs, and IR builders.
- `tests/nord_formats.rs` — Native integration tests using synthetic binary encoders/fixtures for `.npno`, `.nsmp` v2, `.nsmp3`, and `.nsmp4`.

## Non-Negotiable Constraints

1. **Zero external dependencies:** Keep `[dependencies]` empty in `Cargo.toml`. Avoid pulling in `serde` or other crates so the `.wasm` binary stays compact (~100 KiB) and builds completely offline.
2. **Strict `sb_v1` WASM ABI:**
   - Only import from `sb_host`: `read_target_file`, `target_file_size`, `set_error`, `set_output_bank`.
   - Never introduce WASI or `env` imports (SampleBench runs `wasmtime` without WASI).
   - Export only `memory`, `sb_alloc`, `sb_dealloc`, `sb_read`.
   - Read-only extension: `can_write = false` in `extension.toml`, `network = false`.
3. **WASM memory discipline (1 GiB ceiling):**
   - Never buffer the entire raw input file in memory alongside decoded `f32` PCM.
   - Compute checksums in streaming 64 KiB chunks and decode record-by-record / chunk-by-chunk via `ByteSource`.
   - Always calculate exact `total_pcm_samples` first and pre-allocate `vec![0.0f32; total_pcm_samples]` once to avoid `Vec` doubling spikes.
4. **SampleBench IR invariants:**
   - Always run `bank.validate()?` before returning or calling `set_output_bank`.
   - Stereo samples must be canonical 2-channel planar (`num_channels = 2`, `paired_stereo_index = null`).
   - `Zone::attenuation_db` must be finite and `>= 0.0` (fold positive gains into `Instrument::gain_db`).
   - When emitting `Zone::articulation`, serialize all `Articulation` fields explicitly so deserialization does not depend on host `#[serde(default)]` attributes.
5. **NPNO layer & envelope conventions:**
   - All NPNO flag groups belong as `Layer`s of the **same `Instrument`**:
     - `flags == 0` → Layer `"Attack"` (`TriggerMode::Attack`)
     - `flags == 1` → Layer `"Pedal"` (`TriggerMode::Attack`)
     - `flags == 2` → Layer `"Release"` (`TriggerMode::Release`)
   - Post-loop decay (`+0x2E`, Q1.23) on looped attack/pedal records maps to `Zone.articulation.amp_envelope` (`hold_secs = loop_start / 44100.0`, `decay_secs = RT60`, `sustain_level = 0.0`, `release_secs = 0.25`).
6. **Git hygiene:**
   - Local reference directories `nord_file_docs/` and `samplebench_docs/`, as well as `target/`, `dist/`, and `.idea/`, are intentionally gitignored. Never force-add or commit them.

## Verification Checklist

Before completing any change, run all of the following and ensure zero warnings/errors:

```bash
cargo test
cargo clippy --all-targets -- -D warnings
./scripts/build.sh
```

When modifying `src/lib.rs` or build flags, also verify that `dist/nord_reader.wasm` imports only `sb_host.*` and exports `memory`, `sb_alloc`, `sb_dealloc`, and `sb_read`.
