"""ComfyUI nodes for BF16 FLUX loading and VAE decoding after GPU offload."""

import comfy.model_management
import comfy.sd
import comfy.utils
import folder_paths
import nodes
import torch


class BF16FluxLoader:
    RETURN_TYPES = ("MODEL",)
    FUNCTION = "load"
    CATEGORY = "loaders"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "unet_name": (folder_paths.get_filename_list("diffusion_models"),)
            }
        }

    def load(self, unet_name):
        path = folder_paths.get_full_path_or_raise("diffusion_models", unet_name)
        weights = comfy.utils.load_torch_file(path, safe_load=True)
        model = comfy.sd.load_diffusion_model_state_dict(
            weights, model_options={"dtype": torch.bfloat16}
        )
        return (model,)


class BF16FluxCheckpoint:
    RETURN_TYPES = ("MODEL", "CLIP", "VAE")
    FUNCTION = "load"
    CATEGORY = "loaders"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"ckpt_name": (folder_paths.get_filename_list("checkpoints"),)}
        }

    def load(self, ckpt_name, *, convert_weights=None):
        path = folder_paths.get_full_path_or_raise("checkpoints", ckpt_name)
        weights = comfy.utils.load_torch_file(path, safe_load=True)
        if convert_weights is not None:
            convert_weights(weights)
        model, clip, vae, _ = comfy.sd.load_state_dict_guess_config(
            weights,
            model_options={"dtype": torch.bfloat16},
            te_model_options={"dtype": torch.bfloat16},
            disable_dynamic=True,
        )
        return model, clip, vae


class OffloadedVAEDecode(nodes.VAEDecode):
    def decode(self, vae, samples):
        comfy.model_management.unload_all_models()
        comfy.model_management.soft_empty_cache()
        return super().decode(vae, samples)


NODE_CLASS_MAPPINGS = {
    "TianyiBF16FluxCheckpoint": BF16FluxCheckpoint,
    "TianyiBF16FluxLoader": BF16FluxLoader,
    "TianyiOffloadedVAEDecode": OffloadedVAEDecode,
}
