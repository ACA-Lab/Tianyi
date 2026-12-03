#!/usr/bin/env bash
set -euo pipefail

revision=58c65a8b8efdd613e8174c2ea924e89c953732ca
source_dir=$(mktemp -d)
curl -fsSL "https://codeload.github.com/zelaki/ReDi/tar.gz/$revision" |
    tar -xz -C "$source_dir" --strip-components=1 --wildcards '*/models.py' '*/transport/*.py'
export PYTHONPATH="$source_dir:${PYTHONPATH}"
exec "$@"
