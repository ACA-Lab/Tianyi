#!/usr/bin/env bash
set -eu

here=$(cd "$(dirname "$0")" && pwd)
source_dir=$(mktemp -d)
trap 'find "$source_dir" -depth -delete' EXIT
revision=215fa7dc8adbc76cb183b4704c463b312181d3d1
curl -fsSL "https://codeload.github.com/NJU-PCALab/OpenVid/tar.gz/$revision" -o "$source_dir/openvid.tar.gz"
tar -xzf "$source_dir/openvid.tar.gz" -C "$source_dir" --strip-components=1 --wildcards '*/openvid'
patch --fuzz=0 -d "$source_dir" -p1 < "$here/inference.patch"
if [ "$1" = --patch ]; then
    patch --fuzz=0 -d "$source_dir" -p1 < "$2"
    shift 2
fi
export PYTHONPATH="$source_dir:$PYTHONPATH"
"$@"
