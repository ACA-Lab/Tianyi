#!/usr/bin/env bash
set -eu

# The upstream package-level exports also import its audio and training stacks.
# Install the native CogVideoX and Wan2.1 modules and their single-GPU dependencies.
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
    config/wan2.1/wan_civitai.yaml
    config/wan2.2/wan_civitai_i2v.yaml
    config/wan2.2/wan_civitai_5b.yaml
    config/wan2.2/wan_civitai_t2v.yaml
    videox_fun/models/wan_transformer3d_vace.py
    videox_fun/pipeline/pipeline_wan2_2_vace_fun.py
    asset/pose.mp4
    videox_fun/pipeline/pipeline_wan2_2_fun_inpaint.py
    videox_fun/pipeline/pipeline_wan2_2_fun_control.py
    videox_fun/models/wan_vae3_8.py
    videox_fun/utils/group_offload.py
    videox_fun/utils/lora_utils.py
    asset/Pan_Left.txt
    videox_fun/data/utils.py
    videox_fun/models/wan_transformer3d.py
    videox_fun/models/wan_text_encoder.py
    videox_fun/models/wan_image_encoder.py
    videox_fun/models/wan_xlm_roberta.py
    videox_fun/models/wan_camera_adapter.py
    videox_fun/models/wan_vae.py
    videox_fun/models/cache_utils.py
    videox_fun/dist/wan_xfuser.py
    videox_fun/utils/cfg_optimization.py
    videox_fun/utils/fp8_optimization.py
    videox_fun/utils/fm_solvers.py
    videox_fun/utils/fm_solvers_unipc.py
    videox_fun/pipeline/pipeline_wan_fun_control.py
    videox_fun/pipeline/pipeline_wan_fun_inpaint.py
)
for file in "${files[@]}"; do
    mkdir -p "$root/$(dirname "$file")"
    if [[ -n "${VIDEOX_SOURCE:-}" ]]; then
        cp "$VIDEOX_SOURCE/$file" "$root/$file"
    else
        curl -fsSL --retry 3 "$base/$file" -o "$root/$file"
    fi
done
pkg="$root/videox_fun"
touch "$pkg/__init__.py" "$pkg/pipeline/__init__.py" "$pkg/utils/__init__.py"
cat > "$pkg/models/__init__.py" <<'PY'
from transformers import AutoTokenizer, T5EncoderModel, T5Tokenizer

from .cogvideox_transformer3d import CogVideoXTransformer3DModel
from .cogvideox_vae import AutoencoderKLCogVideoX
from .wan_image_encoder import CLIPModel
from .wan_text_encoder import WanT5EncoderModel
from .wan_transformer3d import Wan2_2Transformer3DModel, WanTransformer3DModel
from .wan_transformer3d_vace import VaceWanTransformer3DModel
from .wan_vae import AutoencoderKLWan
PY
cat > "$pkg/utils/__init__.py" <<'PYINIT'
from .cfg_optimization import cfg_skip
PYINIT
cat > "$pkg/dist/__init__.py" <<'PY'
from .fuser import (
    get_sequence_parallel_rank,
    get_sequence_parallel_world_size,
    get_sp_group,
    xFuserLongContextAttention,
)
from .wan_xfuser import usp_attn_forward
PY
# Match the archived fallback for a single device without xFuser.
sed -i 's/^    xFUserLongContextAttention = None/    xFuserLongContextAttention = None/' "$pkg/dist/fuser.py"
# Both published checkpoints already use native attention keys. Modern Diffusers
# removed its converter for deprecated keys.
sed -i 's/^                model\._convert_deprecated_attention_blocks(state_dict)$/                if hasattr(model, "_convert_deprecated_attention_blocks"):\n                    model._convert_deprecated_attention_blocks(state_dict)/' "$pkg/models/cogvideox_transformer3d.py"
