#!/usr/bin/env bash
set -eu

# The upstream package-level exports also import its audio and training stacks.
# Install the native CogVideoX modules and their single-GPU dependencies.
root=/opt/tianyi/videox-fun
base="https://raw.githubusercontent.com/aigc-apps/VideoX-Fun/$VIDEOX_FUN_REVISION"
files=(
    LICENSE
    videox_fun/models/attention_kernel.py
    videox_fun/models/attention_utils.py
    videox_fun/models/cogvideox_transformer3d.py
    videox_fun/models/cogvideox_vae.py
    videox_fun/dist/cogvideox_xfuser.py
    videox_fun/dist/fuser.py
    videox_fun/pipeline/pipeline_cogvideox_fun_inpaint.py
    videox_fun/utils/utils.py
)
for file in "${files[@]}"; do
    mkdir -p "$root/$(dirname "$file")"
    curl -fsSL --retry 3 "$base/$file" -o "$root/$file"
done
pkg="$root/videox_fun"
touch "$pkg/__init__.py" "$pkg/pipeline/__init__.py" "$pkg/utils/__init__.py"
cat > "$pkg/models/__init__.py" <<'PY'
from transformers import T5EncoderModel, T5Tokenizer

from .cogvideox_transformer3d import CogVideoXTransformer3DModel
from .cogvideox_vae import AutoencoderKLCogVideoX
PY
cat > "$pkg/dist/__init__.py" <<'PY'
from .fuser import (
    get_sequence_parallel_rank,
    get_sequence_parallel_world_size,
    get_sp_group,
    xFuserLongContextAttention,
)
PY
# Match the archived fallback for a single device without xFuser.
sed -i 's/^    xFUserLongContextAttention = None/    xFuserLongContextAttention = None/' "$pkg/dist/fuser.py"
# Both published checkpoints already use native attention keys. Modern Diffusers
# removed its converter for deprecated keys.
sed -i 's/^                model\._convert_deprecated_attention_blocks(state_dict)$/                if hasattr(model, "_convert_deprecated_attention_blocks"):\n                    model._convert_deprecated_attention_blocks(state_dict)/' "$pkg/models/cogvideox_transformer3d.py"
