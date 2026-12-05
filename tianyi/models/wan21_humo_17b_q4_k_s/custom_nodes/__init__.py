"""Image-only HuMo conditioning for the Wan2.1 ComfyUI graph."""

import comfy.model_management
import comfy.utils
import node_helpers
import torch


class HuMoImageOnlyConditioning:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "vae": ("VAE",),
                "width": ("INT", {"default": 832, "min": 16, "max": 4096, "step": 16}),
                "height": ("INT", {"default": 480, "min": 16, "max": 4096, "step": 16}),
                "length": ("INT", {"default": 33, "min": 1, "max": 4096, "step": 4}),
                "batch_size": ("INT", {"default": 1, "min": 1, "max": 64}),
                "ref_image": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("CONDITIONING", "CONDITIONING", "LATENT")
    FUNCTION = "execute"
    CATEGORY = "model/conditioning/wan/humo"

    def execute(
        self, positive, negative, vae, width, height, length, batch_size, ref_image
    ):
        latent_frames = (length - 1) // 4 + 1
        device = comfy.model_management.intermediate_device()
        latent = torch.zeros(
            (batch_size, 16, latent_frames, height // 8, width // 8), device=device
        )
        image = comfy.utils.common_upscale(
            ref_image[:1].movedim(-1, 1), width, height, "bilinear", "center"
        ).movedim(1, -1)
        reference = vae.encode(image[..., :3])
        positive = node_helpers.conditioning_set_values(
            positive, {"reference_latents": [reference]}, append=True
        )
        negative = node_helpers.conditioning_set_values(
            negative, {"reference_latents": [torch.zeros_like(reference)]}, append=True
        )
        # HuMo appends the reference frame itself. Zero audio covers the generated frames.
        audio = torch.zeros((batch_size, latent_frames, 8, 5, 1280), device=device)
        positive = node_helpers.conditioning_set_values(
            positive, {"audio_embed": audio}
        )
        negative = node_helpers.conditioning_set_values(
            negative, {"audio_embed": audio}
        )
        return positive, negative, {"samples": latent}


NODE_CLASS_MAPPINGS = {"HuMoImageOnlyConditioning": HuMoImageOnlyConditioning}
