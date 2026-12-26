#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --qr-art -m tianyi.platforms.MLU_590.qrcode_controlnet_sd15.infer "$@"
