"""Inject noise between the two sampling stages of the BLAZE workflow."""

import torch


class InjectLatentNoise:
    """Match InjectLatentNoise+ from cubiq/ComfyUI_essentials at cb5c69c."""

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "inject"
    CATEGORY = "sampling"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent": ("LATENT",),
                "noise_seed": ("INT", {"min": 0, "max": 2**64 - 1}),
                "noise_strength": ("FLOAT", {"default": 0.28}),
            }
        }

    def inject(self, latent, noise_seed, noise_strength):
        torch.manual_seed(noise_seed)
        samples = latent["samples"]
        noisy = samples.clone() + torch.randn_like(samples) * noise_strength
        return ({**latent, "samples": noisy},)


NODE_CLASS_MAPPINGS = {"InjectLatentNoise+": InjectLatentNoise}
