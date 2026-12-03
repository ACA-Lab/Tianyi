#!/usr/bin/env bash
set -euo pipefail

revision=b47cbe67363dee647cabe7564200cac3816cf454
source_dir=$(mktemp -d)
curl -fsSL "https://codeload.github.com/borisdayma/vqgan-jax/tar.gz/$revision" |
    tar -xz -C "$source_dir" --strip-components=1 --wildcards '*/configuration_vqgan.py' '*/modeling_flax_vqgan.py'
# Transformers passes _do_init to the wrapper, while the Flax module accepts only model options.
patch -s -p1 -d "$source_dir" < "$(dirname "$0")/flax-init.patch"
export PYTHONPATH="$source_dir:${PYTHONPATH}"
exec "$@"
