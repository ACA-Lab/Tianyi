#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "$0")/../../../.." && pwd)
code=${1:?Usage: render.sh GENERATED_CODE OUTPUT_MESH}
mesh=${2:?Usage: render.sh GENERATED_CODE OUTPUT_MESH}
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
mkdir -m 0777 "$scratch/output"
install -m 0644 "$code" "$scratch/code.py"
install -m 0644 "$root/tianyi/models/meshcoder/render.py" "$scratch/render.py"

docker run --rm --init --network none --read-only --cap-drop ALL \
    --memory=4g --pids-limit=384 --user 65534:65534 \
    --security-opt=no-new-privileges \
    --tmpfs /tmp:rw,nosuid,nodev,size=512m -e HOME=/tmp \
    -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=1 \
    -e PYTHONPATH=/opt/tianyi/meshcoder/src:/opt/tianyi/meshcoder/blender-deps \
    --mount "type=bind,src=$scratch/code.py,dst=/input/code.py,readonly" \
    --mount "type=bind,src=$scratch/render.py,dst=/input/render.py,readonly" \
    --mount "type=bind,src=$scratch/output,dst=/output" \
    --entrypoint /opt/tianyi/blender/blender "${TIANYI_MLU_IMAGE:-tianyi:mlu590-comfyui}" \
    --background --factory-startup --threads 8 --disable-autoexec --python-use-system-env \
    --python-exit-code 1 --python /input/render.py

mkdir -p -- "$(dirname "$mesh")"
mv -- "$scratch/output/mesh.ply" "$mesh"
