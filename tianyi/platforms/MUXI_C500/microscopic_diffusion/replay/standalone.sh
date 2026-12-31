#!/usr/bin/env bash
# Use a single render node already allocated by the host scheduler.
set -euo pipefail
cd "$(dirname "$0")"
render=${MUXI_RENDER_DEVICE:?set the assigned render node}
if [[ -n "${MUXI_GPU_LOCK_CONTROL:-}" || -n "${MUXI_HEALTH_DIR:-}" ]]; then
    echo "Use run_full.sh under the production controller." >&2
    exit 1
fi
[[ $render =~ ^/dev/dri/renderD[0-9]+$ && -c $render ]]
out=$(realpath -e "${1:?supply an empty output directory}")
test -z "$(find "$out" -mindepth 1 -print -quit)"
source ./container.sh
test "$(sha256sum "$TRITON_ROOT/triton/_C/libtriton.so" | cut -d' ' -f1)" = f8f1aded0e807df588b1fecce591b4848b648882b8d0b310673a6acb167569a1
sed 's@  hf/@  @' weights.sha256 | (cd "$HF_HOME" && sha256sum --quiet -c -)
docker run --rm --pull never --read-only --log-driver none --tmpfs /tmp:rw,exec,size=4g \
    --memory 28g --device /dev/mxcd --device "$render" "${opts[@]}" \
    -v "$out:/outputs" -e SAMPLE_COUNT=100 -e RENDER="${render##*/}" \
    -e PYTHONPATH="$inferpath" -- "${py[@]}" observe.py
bash score.sh "$out"
python3 -B summary.py "$out" > "$out/geneval_metrics.json"
cat "$out/geneval_metrics.json"
