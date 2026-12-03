#!/usr/bin/env bash
set -euo pipefail

source_dir=$(mktemp -d)
revision=d048cc3e132001636dd35114720c4754295d1e52
source_url="https://raw.githubusercontent.com/CVL-UESTC/Internal-Guidance/$revision/SiT"
package="$source_dir/internal_guidance"
mkdir -p "$package/models"
curl -fsSL --retry 3 "$source_url/models/sit.py" -o "$package/models/sit.py"
curl -fsSL --retry 3 "$source_url/samplers.py" -o "$package/samplers.py"
export PYTHONPATH="$source_dir${PYTHONPATH:+:$PYTHONPATH}"
exec python3 -m tianyi.models.sit_xl_internal_guidance.infer "$@"
