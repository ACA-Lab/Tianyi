#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "$0")/../../.." && pwd)
code=$(realpath "${1:?Usage: render.sh GENERATED_CODE OUTPUT_MESH}")
mesh=${2:?Usage: render.sh GENERATED_CODE OUTPUT_MESH}
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT

"$root/scripts/run_a100.sh" a100-cu124-meshcoder --build-only
docker run --rm --init --network none --read-only --cap-drop ALL \
    --memory=4g --pids-limit=128 \
    --security-opt=no-new-privileges --user "$(id -u):$(id -g)" \
    --tmpfs /tmp:rw,nosuid,nodev,size=512m -e HOME=/tmp \
    -e PYTHONPATH=/opt/tianyi/meshcoder/src:/opt/python310/lib/python3.10/site-packages:/opt/3dtopia-env/lib/python3.10/site-packages \
    --mount "type=bind,src=$code,dst=/input/code.py,readonly" \
    --mount "type=bind,src=$root/tianyi/models/meshcoder/render.py,dst=/input/render.py,readonly" \
    --mount "type=bind,src=$scratch,dst=/output" \
    tianyi:a100-cu124 /opt/blender-4.0.2/blender --background --factory-startup \
    --disable-autoexec --python-use-system-env --python-exit-code 1 \
    --python /input/render.py
mkdir -p -- "$(dirname "$mesh")"
mv -- "$scratch/mesh.ply" "$mesh"
