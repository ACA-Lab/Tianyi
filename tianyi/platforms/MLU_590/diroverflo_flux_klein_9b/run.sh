#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --diroverflo-klein -m tianyi.platforms.MLU_590.diroverflo_flux_klein_9b.infer "$@"
