#!/usr/bin/env bash
# Assemble the controller patch in a private directory, leaving the checkout unchanged.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../../../.." && pwd)
work=$(realpath -m -- "${1:?provide a new staging directory}")
case "$work/" in "$repo/"*) echo "Use a directory outside the checkout." >&2; exit 1;; esac
mkdir -p -- "$(dirname "$work")"
mkdir -- "$work"
cd "$work"
while read -r sum file; do
    case "$file" in
        tianyi/*|evaluation/*)
            mkdir -p -- "$(dirname "$file")"
            cp -- "$repo/$file" "$file" ;;
    esac
done < "$here/sources.sha256"
git apply --check "$here/Tianyi-v2.patch"
git apply "$here/Tianyi-v2.patch"
sha256sum -c --quiet "$here/sources.sha256"
cp -- "$here"/{preflight.sh,container.sh,contract.json,requests.jsonl,geneval.jsonl,control-trace.jsonl,weights.sha256,generate.sh,run_full.sh,run_single.sh,score.sh,summary.py,standalone.sh,fetch.sh,aoss.tsv} .
cp -- "$here/observe.py.orig" observe.py
echo "970ef06b2919bb628af51efc6edd3f04a67f99de19a21658f4d364d0c65c38e0  observe.py" | sha256sum -c --quiet -
echo "C500 workspace ready at $work"
