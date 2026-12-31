#!/bin/bash
set -euo pipefail
count=$1
out=$(realpath -e "$2")
source "$(dirname "$0")/container.sh"
test "$count" = 100 || test "$count" = 1
test ! -e "$out/trace.jsonl"
if [[ -n "${MUXI_GPU_LOCK_CONTROL:-}" ]]; then
    render=$(python3 -B -c 'from resource_check import healthy_card;print(healthy_card()["render"])')
    runtime=(docker run --rm --pull never --read-only --log-driver none --tmpfs /tmp:rw,exec,size=4g --memory 28g --device /dev/mxcd --device "$render")
else
    test "$count" = 1 || { echo "Full production runs require the controller." >&2; exit 1; }
    render=$(python3 -B -c 'from resource_check import healthy_card;print(healthy_card()["render"])')
    runtime=(muxi-smoke "$MUXI_GPU_IDS" --tmpfs /tmp:exec)
fi
"${runtime[@]}" "${opts[@]}" -v "$out:/outputs" -e SAMPLE_COUNT="$count" -e RENDER="${render##*/}" -e PYTHONPATH="$inferpath" -- "${py[@]}" observe.py
