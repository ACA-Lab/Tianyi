#!/usr/bin/env bash
set -euo pipefail

source_dir=$(mktemp -d)
trap 'rm -rf "$source_dir"' EXIT
fetch_source() {
    local target=$1 repo=$2 revision=$3
    shift 3
    git init --quiet "$target"
    git -C "$target" remote add origin "https://github.com/$repo.git"
    git -C "$target" sparse-checkout set "$@"
    git -C "$target" -c http.version=HTTP/1.1 fetch --quiet --depth=1 \
        --filter=blob:none origin "$revision"
    git -C "$target" -c http.version=HTTP/1.1 checkout --quiet --detach FETCH_HEAD
}
fetch_source "$source_dir/livetalk" GAIR-NLP/LiveTalk \
    e0d555fc5edf8516fbed2c955f1c0f4b32476abb configs demo_utils model pipeline scripts utils wan
fetch_source "$source_dir/livetalk/OmniAvatar" Omni-Avatar/OmniAvatar \
    1536bf31abaec74364fb7d5883470d5b23ffa7f8 OmniAvatar scripts
(cd "$source_dir/livetalk" && bash scripts/add_patch.sh)

LIVETALK_SOURCE="$source_dir/livetalk" \
    PYTHONPATH="$source_dir/livetalk:$source_dir/livetalk/OmniAvatar:$PYTHONPATH" \
    python -m tianyi.models.livetalk.infer "$@"
