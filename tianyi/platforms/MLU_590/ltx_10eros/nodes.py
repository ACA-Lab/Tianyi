"""Keep the A100 split between resident and on-demand LoRA weights."""

from functools import wraps

import comfy.model_management as management
from comfy.model_base import LTXAV

from tianyi.platforms.MLU_590.comfy_krea import install_er_sde_cpu_schedule
from tianyi.platforms.MLU_590.ltx_ancestral import install_sampler
from tianyi.platforms.MLU_590.ltx_rms_norm import install_bf16_rms_norm

NODE_CLASS_MAPPINGS = {}


def install_offload():
    load = management.LoadedModel.model_load
    denoiser = None
    first = True

    @wraps(load)
    def load_model(self, lowvram_model_memory=0, force_patch_weights=False):
        nonlocal denoiser, first
        model = self.model.model
        if isinstance(model, LTXAV):
            # The first clip loads before ComfyUI caches the two decoders.
            first = denoiser is None
            denoiser = self.model
            budget = 33_992_013_250 if first else 33_943_642_439
            lowvram_model_memory = budget - denoiser.loaded_size()
        elif denoiser is not None:
            if type(model).__name__ == "AudioVAE":
                size = 320_937_656 if first else 272_566_845
                denoiser.partially_unload(denoiser.offload_device, size)
            elif type(model).__name__ == "VideoVAE":
                denoiser.partially_unload(denoiser.offload_device, 1_510_599_557)
        return load(self, lowvram_model_memory, force_patch_weights)

    management.LoadedModel.model_load = load_model


install_offload()
install_bf16_rms_norm()
install_er_sde_cpu_schedule()
install_sampler()
