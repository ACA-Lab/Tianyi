#!/usr/bin/env bash
set -euo pipefail

source_dir=$(mktemp -d)
revision=754f12ba7cf4f6a1e72827848e09cea9a0bd14ae
curl -fsSL --retry 3 "https://codeload.github.com/VITA-Group/Neon/tar.gz/$revision"     | tar xz -C "$source_dir" --strip-components=1 --wildcards '*/edm'
export TIANYI_NEON_SOURCE="$source_dir/edm"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
exec python3 -m tianyi.models.neon_edm_ffhq.infer "$@"
