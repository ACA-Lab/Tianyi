#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --sd-vae-ft-mse -m tianyi.platforms.MLU_590.sd_vae_ft_mse.infer "$@"
