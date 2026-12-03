#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../.." && pwd)
output=/outputs/fbanime_gan/cc_anime_images
IFS=, read -ra devices <<< "${GPU_ID:-0,1,2}"
pids=()
for index in "${!devices[@]}"; do
    GPU_ID=${devices[$index]} bash "$root/tianyi/models/fbanime_gan/run.sh" \
        --count 100 --shard-index "$index" --shard-count "${#devices[@]}" \
        --output-dir "$output/generated" &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
    wait "$pid" || status=$?
done
if [ "$status" -ne 0 ]; then
    exit "$status"
fi

GPU_ID=${devices[0]} exec "$root/scripts/run_a100.sh" a100-cu124 \
    python3 -m evaluation.cc_anime_images.evaluate \
    --generated "$output/generated" --output "$output/metrics.json"
