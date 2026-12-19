#!/usr/bin/env bash
set -eu

root=$(mktemp -d)
revision=aa04a53c6542581b5b0a6faa575865d2d57b5243
curl -fsSL "https://codeload.github.com/Yukun-Huang/DreamCube/tar.gz/$revision" \
    | tar xz --strip-components=1 -C "$root" --wildcards '*/app.py' '*/models' '*/utils' '*/external' '*/README.md'
patch -p1 --fuzz=0 -d "$root" < "$(dirname "$0")/inference.patch"
if [ "$1" = --patch ]; then
    patch -p1 --fuzz=0 -d "$root" < "$2"
    shift 2
fi
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
exec "$@"
