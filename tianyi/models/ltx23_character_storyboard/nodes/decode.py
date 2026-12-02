"""Release the sampled model before decoding the storyboard on the A100."""

from comfy import model_management
from nodes import VAEDecodeTiled


class StoryboardVAEDecodeTiled(VAEDecodeTiled):
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"samples": ("LATENT",), "vae": ("VAE",)}}

    def decode(self, vae, samples):
        model_management.unload_all_models()
        model_management.soft_empty_cache()
        return super().decode(
            vae,
            samples,
            tile_size=256,
            overlap=64,
            temporal_size=128,
            temporal_overlap=8,
        )


NODE_CLASS_MAPPINGS = {"StoryboardVAEDecodeTiled": StoryboardVAEDecodeTiled}
