#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --set14-vae -m tianyi.platforms.MLU_590.furception_vae.infer "$@"
