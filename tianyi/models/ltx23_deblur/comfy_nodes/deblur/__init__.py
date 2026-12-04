"""ComfyUI nodes for the deblur graph's PNG guide, LoRAs and GPU VAE decode."""

from pathlib import Path

import comfy.lora
import comfy.lora_convert
import comfy.model_management
import comfy.utils
import folder_paths
import numpy as np
import torch
from nodes import VAEDecodeTiled
from PIL import Image
from safetensors import safe_open


class LockedRestorationFixture:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"folder": ("STRING",)},
            "optional": {"count": ("INT", {"default": 33, "min": 1})},
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "load"
    CATEGORY = "ltx/deblur"

    def load(self, folder, count=33):
        guide = Path(folder_paths.get_input_directory()) / folder
        frames = []
        for path in sorted(guide.glob("*.png")):
            with Image.open(path) as image:
                pixels = np.asarray(image.convert("RGB"), dtype=np.float32)
            frames.append(torch.from_numpy(pixels / 255.0))
        if len(frames) != count:
            raise ValueError(f"{guide} must contain {count} guide frames")
        return (torch.stack(frames),)


class CompleteActualLoraLoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "lora_name": (folder_paths.get_filename_list("loras"),),
                "strength_model": ("FLOAT", {"default": 1.0}),
                "expected_pairs": ("INT", {"min": 1}),
            }
        }

    RETURN_TYPES = ("MODEL", "FLOAT")
    FUNCTION = "load"
    CATEGORY = "ltx/deblur"

    def load(self, model, lora_name, strength_model, expected_pairs):
        path = folder_paths.get_full_path_or_raise("loras", lora_name)
        with safe_open(path, framework="pt", device="cpu") as weights:
            metadata = weights.metadata() or {}
        state = comfy.utils.load_torch_file(path, safe_load=True)
        keys = comfy.lora.model_lora_keys_unet(model.model, {})
        patches = comfy.lora.load_lora(comfy.lora_convert.convert_lora(state), keys)
        loaded = model.clone()
        accepted = loaded.add_patches(patches, strength_model)
        if len(patches) != expected_pairs or set(accepted) != set(patches):
            raise ValueError(
                f"{lora_name} did not apply all {expected_pairs} LoRA pairs"
            )
        return loaded, float(metadata.get("reference_downscale_factor", "1"))


class ProfileOfficialGpuTiledDecode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"samples": ("LATENT",), "vae": ("VAE",)},
            "optional": {
                "temporal_size": ("INT", {"default": 128, "min": 1}),
                "temporal_overlap": ("INT", {"default": 8, "min": 0}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "decode"
    CATEGORY = "ltx/deblur"

    def decode(self, samples, vae, temporal_size=128, temporal_overlap=8):
        comfy.model_management.unload_all_models()
        comfy.model_management.soft_empty_cache()
        return VAEDecodeTiled().decode(
            vae,
            samples,
            tile_size=256,
            overlap=64,
            temporal_size=temporal_size,
            temporal_overlap=temporal_overlap,
        )


NODE_CLASS_MAPPINGS = {
    "LockedRestorationFixture": LockedRestorationFixture,
    "CompleteActualLoraLoader": CompleteActualLoraLoader,
    "ProfileOfficialGpuTiledDecode": ProfileOfficialGpuTiledDecode,
}
