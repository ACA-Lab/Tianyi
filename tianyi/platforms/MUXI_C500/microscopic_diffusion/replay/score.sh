#!/bin/bash
set -euo pipefail
out=$(realpath -e "$1")
test -d "$out/images" && test ! -e "$out/geneval_results.jsonl"
source "$(dirname "$0")/container.sh"
"${cpu[@]}" "${opts[@]}" -v "$out:/outputs" -e PYTHONPATH=/workspace:/opt/tianyi/geneval "${py[@]}" -m evaluation.geneval._detect_MUXIC500 /outputs/images /outputs/geneval_results.jsonl
