#!/usr/bin/env bash
set -euo pipefail

cd /native
src=/source
dst=/opt/tianyi/candle-video
mkdir -p "$src/candle" "$src/candle-video" "$dst"
tar -xzf /tmp/candle.tgz -C "$src/candle" --strip-components=1
tar -xzf /tmp/candle-video.tgz -C "$src/candle-video" --strip-components=1
cp candle-video.lock "$src/candle-video/Cargo.lock"
patch -d "$src" -p1 --fuzz=0 < candle.patch
core="$src/candle/candle-core"
mkdir "$core/src/mlu_backend"
cp build.rs "$core"
cp mlu_backend.rs "$core/src"
cp shim.cc shim.h "$core/src/mlu_backend"

export PATH="/rust/bin:$PATH"
export CARGO_TARGET_DIR=/tmp/target
cargo build --locked --release --no-default-features --features mlu --jobs 8 \
    --manifest-path "$src/candle-video/Cargo.toml" --example ltx-video
cp "$CARGO_TARGET_DIR/release/examples/ltx-video" "$dst"
cp "$src/candle-video/LICENSE" "$src/candle"/LICENSE-* "$dst"
