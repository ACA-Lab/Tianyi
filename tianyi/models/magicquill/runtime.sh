#!/usr/bin/env bash
set -eu

revision=8958300027238b259cfcabbc8aa38793d7c4ac47
source_dir=$(mktemp -d)
trap 'rm -rf "$source_dir"' EXIT
curl -fsSL "https://codeload.github.com/magic-quill/MagicQuill/tar.gz/$revision" -o "$source_dir/source.tgz"
tar -xzf "$source_dir/source.tgz" -C "$source_dir" --strip-components=1 --wildcards '*/MagicQuill' '*/LICENSE'
ln -s /workspace/tianyi/models/magicquill/progress.py "$source_dir/gradio.py"
PYTHONPATH="$source_dir:$source_dir/MagicQuill:$PYTHONPATH" python -m tianyi.models.magicquill.infer "$@"
