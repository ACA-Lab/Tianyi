"""Release the video transformer before tiled GPU decoding."""

import comfy.model_management as mm
from nodes import VAEDecodeTiled


class UnloadAndDecodeLTX:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"samples": ("LATENT",), "vae": ("VAE",)}}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "decode"
    CATEGORY = "latent/video"

    def decode(self, samples, vae):
        mm.unload_all_models()
        mm.soft_empty_cache()
        return VAEDecodeTiled().decode(
            vae,
            samples,
            tile_size=256,
            overlap=64,
            temporal_size=128,
            temporal_overlap=8,
        )


NODE_CLASS_MAPPINGS = {"UnloadAndDecodeLTX": UnloadAndDecodeLTX}
