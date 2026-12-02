#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
if [ "$#" -eq 0 ]; then
    set -- --image /opt/3dtopia-xl/assets/examples/cup_rgba.png --output /outputs/threedtopia_xl/cup.glb
fi
exec "$root/scripts/run_a100.sh" a100-cu124-3dtopia python -m tianyi.models.threedtopia_xl.infer "$@"
