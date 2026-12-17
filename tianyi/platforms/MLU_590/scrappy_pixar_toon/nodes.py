"""Reproduce the A100 low-VRAM LoRA placement for the 17-frame workflow."""

from functools import wraps

import comfy.model_management as management
from comfy.model_base import LTXAV

from tianyi.platforms.MLU_590.ltx23_claymation.lora import install_lora

from .style import NODE_CLASS_MAPPINGS as NODE_CLASS_MAPPINGS
from .style import install_bf16_rms_norm, install_sampler

# The A100 run rebuilt the LoRA patches after the first clip. Later clips
# reuse the resident layers and request only the remaining bytes.
FIRST_LOAD = 34_540_282_184
RELOAD = 34_397_539_533
INCREMENT = 89_099_469


def install_weight_budget():
    load = management.LoadedModel.model_load
    requests = iter((FIRST_LOAD, RELOAD))

    @wraps(load)
    def load_model(self, lowvram_model_memory=0, force_patch_weights=False):
        if isinstance(self.model.model, LTXAV):
            lowvram_model_memory = next(requests, INCREMENT)
            if lowvram_model_memory == RELOAD:
                self.model.unpatch_model(
                    self.model.offload_device, unpatch_weights=True
                )
        return load(self, lowvram_model_memory, force_patch_weights)

    management.LoadedModel.model_load = load_model


install_weight_budget()
install_sampler()
install_bf16_rms_norm()
install_lora()
