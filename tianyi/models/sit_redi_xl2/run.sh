#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-lumina-next bash /workspace/tianyi/models/sit_redi_xl2/author_source.sh python -m tianyi.models.sit_redi_xl2.infer "$@"
