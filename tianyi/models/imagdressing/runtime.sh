#!/usr/bin/env bash
set -eu

source_dir=$(mktemp -d)
trap 'rm -rf "$source_dir"' EXIT
cp -R /opt/tianyi/imagdressing/source/. "$source_dir/"
PYTHONPATH="$source_dir:$PYTHONPATH" python -m tianyi.models.imagdressing.infer "$@"
