#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-hunyuanimage21 bash -c '
    set -euo pipefail
    revision=307df8801d176740dafb67b2872c831cb9362cf9
    source_dir=$(mktemp -d)
    trap "rm -rf -- \"$source_dir\"" EXIT
    archive_root="HunyuanImage-2.1-$revision"
    curl -fsSL "https://codeload.github.com/Tencent-Hunyuan/HunyuanImage-2.1/tar.gz/$revision" \
        | tar -xz -C "$source_dir" --strip-components=1 "$archive_root/hyimage" "$archive_root/LICENSE" "$archive_root/NOTICE"
    export PYTHONPATH="$source_dir:$PYTHONPATH"
    python -m tianyi.models.hunyuanimage21.infer "$@"
' hunyuanimage21 "$@"
