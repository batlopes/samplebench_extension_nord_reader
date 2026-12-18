#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

cargo build --target wasm32-unknown-unknown --release
mkdir -p dist
cp target/wasm32-unknown-unknown/release/nord_reader.wasm dist/nord_reader.wasm

echo "Built dist/nord_reader.wasm ($(wc -c < dist/nord_reader.wasm) bytes)"
