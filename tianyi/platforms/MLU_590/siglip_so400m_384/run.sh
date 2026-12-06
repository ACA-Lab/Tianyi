#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --inat-retrieval -m tianyi.platforms.MLU_590.siglip_so400m_384.infer "$@"
