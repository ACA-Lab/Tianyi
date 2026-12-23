#!/usr/bin/env bash
set -eu

cd "$1"
lrm=3D_Stage/lrm
sed -i '/^import wandb$/d' "$lrm/utils/saving.py"
sed -i 's/loss: BaseLossConfig = BaseLossConfig()/loss: BaseLossConfig = field(default_factory=BaseLossConfig)/' "$lrm/systems/base.py"
sed -i 's/loss: MultiviewLRMLossConfig = MultiviewLRMLossConfig()/loss: MultiviewLRMLossConfig = field(default_factory=MultiviewLRMLossConfig)/' "$lrm/systems/multiview_lrm.py"
sed -i 's/context_layer.view(\*hidden_states/context_layer.reshape(*hidden_states/' "$lrm/models/tokenizers/dinov2.py"
sed -i 's/cuda:/mlu:/g; s/torch\.cuda\./torch.mlu./g' "$lrm/utils/misc.py"

# Vertex export never rasterizes a texture. Leave the CUDA context uninitialized.
sed -i -E 's/^import nvdiffrast.torch as dr/from __future__ import annotations/; s/self.ctx = self.initialize_context\(context_type, device\)/self.ctx = None/; s/^( +)return dr\./\1import nvdiffrast.torch as dr\n\1return dr./' "$lrm/utils/rasterize.py"
sed -i 's/torch\.cuda\.is_available()/torch.mlu.is_available()/g; s/device="cuda"/device="mlu"/g' \
    2D_Stage/tuneavideo/models/attention.py deps/diffusers/models/attention_processor.py
