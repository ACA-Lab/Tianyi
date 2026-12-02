#!/bin/sh
set -eu

# PyPI names the 0.6.0 wheel py3-none, but its embedded WHEEL tag says cp36-cp36m.
# Keep the published package intact. Its Python 3 binding loads libdecord.so via ctypes.
if ! report=$(python -m pip check); then
    if [ "$report" != "decord 0.6.0 is not supported on this platform" ]; then
        printf '%s\n' "$report" >&2
        exit 1
    fi
fi

clip=$(mktemp --suffix=.mp4)
trap 'rm -f "$clip"' EXIT
ffmpeg -v error -y -f lavfi -i color=red:size=64x64:rate=1 -frames:v 1 -c:v mpeg4 "$clip"
python -c 'import sys, decord; rgb = decord.VideoReader(sys.argv[1])[0].asnumpy(); assert rgb.shape == (64, 64, 3) and rgb[0, 0, 0] > 240' "$clip"
