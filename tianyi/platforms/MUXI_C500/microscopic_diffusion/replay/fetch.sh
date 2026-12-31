#!/usr/bin/env bash
# Fetch the model, reference prompts, detector and runtime directly from Shanghai AOSS.
set -euo pipefail
umask 077
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export NO_PROXY='*' no_proxy='*'
cd "$(dirname "$0")"
base=$PWD
remote=${1:-shanghai}
[[ $remote =~ ^[[:alnum:]_.-]+$ ]]
while IFS=$'\t' read -r hash uri path; do
    [[ $hash =~ ^[0-9a-f]{64}$ && $uri == s3://sh01b-aoss/* && $path != /* && $path != *..* ]]
    mkdir -p "$(dirname "$path")"
    if [[ ! -f $path ]]; then
        rclone copyto "$remote:${uri#s3://}" "$path" --no-traverse --retries 4
    fi
    echo "$hash  $path" | sha256sum -c -
done < aoss.tsv
image=sha256:24632c70ebbbb24bb67fba69f2b03d2cdc33e2f23f98a56139eb2308c96b259f
if ! docker image inspect "$image" >/dev/null 2>&1; then
    zstd -dc runtime/C500_FP16.tar.zst | docker image load
fi
mkdir -p runtime/vendor
tar xf runtime/mx-ops-01.tar.gz -C runtime
tar -xOf hf/tianyi/aux/tianyi.platforms.MUXI_C500.photomaker_v2.capture.tar.gz out/photomaker.npz >runtime/photomaker.npz
docker run --rm --pull never --log-driver none --read-only --network none --entrypoint /bin/bash "$image" \
    -c 'cd /opt/tianyi/imgedit-judge; tar cf - triton triton-*.dist-info' | tar xf - -C runtime/vendor
cat >runtime/env.sh <<'ENV'
base=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export HF_HOME="$base/hf"
export TRITON_ROOT="$base/runtime/vendor"
export PHOTO_OPS="$base/runtime/opt/tianyi/photomaker"
export MATH_TABLE="$base/runtime/photomaker.npz"
ENV
source runtime/env.sh
source container.sh
# Cache the detector's official conversion before mounting the checkpoint tree read-only.
"${cpu[@]}" "${opts[@]}" -v "$base/hf/torch/hub/checkpoints:/hf/torch/hub/checkpoints:rw" \
    -e PYTHONPATH=/workspace:/opt/tianyi/geneval "${py[@]}" -c \
    'from evaluation.geneval._detect_MUXIC500 import clip_weights; print(clip_weights())'
python3 -B - <<'PY'
import json
from pathlib import Path
def rows(file):
    return [json.loads(line) for line in Path(file).read_bytes().splitlines()]
if rows("geneval.jsonl") != rows("hf/tianyi/geneval/evaluation_metadata.jsonl")[:100]:
    raise ValueError("AOSS GenEval inputs differ from the frozen list")
PY
