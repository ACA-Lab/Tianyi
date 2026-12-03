#!/usr/bin/env bash
set -eu

# The Hub release places its package modules and checkpoints in the same directory.
source_dir=$(mktemp -d)
snapshot=$(hf download jadechoghari/mar --revision a89a6d383f64d686dd08f5438a706ef48fe44540 --include '*.py' mar-base.safetensors kl16.safetensors)
ln -s "$snapshot" "$source_dir/mar_source"
export PYTHONPATH="$source_dir${PYTHONPATH:+:$PYTHONPATH}"
exec "$@"
