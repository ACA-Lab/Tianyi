#!/bin/bash
set -euo pipefail
out=$(realpath -e "$1")
source "$(dirname "$0")/container.sh"
"${cpu[@]}" "${opts[@]}" -v "$out:/outputs" -e PYTHONPATH="$inferpath" -e C500_AUDIT_CPU=1 "${py[@]}" observe.py
