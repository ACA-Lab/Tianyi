#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --ip-composition -m tianyi.platforms.MLU_590.shap_e_img2img.infer "$@"
