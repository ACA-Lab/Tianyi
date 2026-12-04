#!/usr/bin/env bash
set -eu

revision=0d5f3ec2d737487a9bb24e4100936ad254780383
source_dir=$(mktemp -d)
trap 'rm -rf "$source_dir"' EXIT
curl -fsSL "https://codeload.github.com/yisol/IDM-VTON/tar.gz/$revision" -o "$source_dir/source.tgz"
tar -xzf "$source_dir/source.tgz" -C "$source_dir" --strip-components=1 --wildcards '*/src' '*/ip_adapter'
PYTHONPATH="$source_dir:$PYTHONPATH" python -m tianyi.models.idm_vton.infer "$@"
