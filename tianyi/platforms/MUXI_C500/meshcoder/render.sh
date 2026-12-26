#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "$0")/../../../.." && pwd)
code=$(realpath "${1:?Usage: render.sh GENERATED_CODE OUTPUT_MESH}")
mesh=$(realpath -m "${2:?Usage: render.sh GENERATED_CODE OUTPUT_MESH}")
image=${TIANYI_MUXI_IMAGE:-tianyi:muxic500}
mkdir -p "$(dirname "$mesh")"
scratch=$(mktemp -d "$(dirname "$mesh")/.meshcoder.XXXXXX")
trap 'rm -rf -- "$scratch"' EXIT

docker run --rm --init --network none --read-only --cap-drop ALL \
    --memory=4g --pids-limit=512 --cpus=8 \
    --security-opt=no-new-privileges --user "$(id -u):$(id -g)" \
    --tmpfs /tmp:rw,nosuid,nodev,size=512m -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 \
    -e OMP_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=4 \
    -e PYTHONPATH=/opt/tianyi/meshcoder/src:/opt/tianyi/meshcoder/deps:/usr/local/lib/python3.10/dist-packages \
    -e LD_LIBRARY_PATH=/opt/mxdriver/lib:/opt/maca/lib:/opt/maca/mxgpu_llvm/lib \
    --volume /opt/maca-3.5.3:/opt/maca:ro --volume /opt/mxdriver:/opt/mxdriver:ro \
    --mount "type=bind,src=$code,dst=/input/code.py,readonly" \
    --mount "type=bind,src=$root/tianyi/models/meshcoder/render.py,dst=/input/render.py,readonly" \
    --mount "type=bind,src=$scratch,dst=/output" \
    --entrypoint /opt/blender-4.0.2/blender "$image" \
    --background --factory-startup --disable-autoexec --threads 8 \
    --python-use-system-env --python-exit-code 1 --python /input/render.py

mv -- "$scratch/mesh.ply" "$mesh"
