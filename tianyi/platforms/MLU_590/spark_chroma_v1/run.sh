#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --spark-chroma-v1 -m tianyi.platforms.MLU_590.spark_chroma_v1.infer "$@"
