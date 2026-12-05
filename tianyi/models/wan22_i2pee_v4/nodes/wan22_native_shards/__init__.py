"""Load the FP16 Wan experts and apply the LoRAs used by the ComfyUI graph."""

from pathlib import Path

import comfy.lora
import comfy.lora_convert
import comfy.model_management
import comfy.sd
import comfy.utils
import folder_paths
import nodes
import torch


class Wan22NativeBranch:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"branch": (["high_noise_model", "low_noise_model"],)}}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "load"
    CATEGORY = "model/loaders"

    def load(self, branch):
        directory = Path(folder_paths.get_folder_paths(branch)[0])
        weights = {}
        for index in range(1, 7):
            filename = (
                directory / f"diffusion_pytorch_model-{index:05d}-of-00006.safetensors"
            )
            weights.update(comfy.utils.load_torch_file(str(filename), safe_load=True))
        model = comfy.sd.load_diffusion_model_state_dict(
            weights, model_options={"dtype": torch.float16}
        )
        return (model,)


class Wan22NativeLoRA:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "lora_name": (folder_paths.get_filename_list("loras"),),
                "strength_model": ("FLOAT", {"default": 1.0}),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "load"
    CATEGORY = "model/loaders"

    def load(self, model, lora_name, strength_model):
        path = folder_paths.get_full_path_or_raise("loras", lora_name)
        weights = comfy.utils.load_torch_file(path, safe_load=True)
        targets = sum(key.endswith(".lora_down.weight") for key in weights)
        key_map = comfy.lora.model_lora_keys_unet(model.model, {})
        patches = comfy.lora.load_lora(
            comfy.lora_convert.convert_lora(weights), key_map
        )
        result = model.clone()
        attached = result.add_patches(patches, strength_model)
        if not targets or len(attached) != targets:
            raise ValueError(f"Attached {len(attached)} of {targets} Wan LoRA targets")
        return (result,)


class Wan22OffloadedDecode:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"samples": ("LATENT",), "vae": ("VAE",)}}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "decode"
    CATEGORY = "latent"

    def decode(self, samples, vae):
        comfy.model_management.unload_all_models()
        comfy.model_management.soft_empty_cache()
        return nodes.VAEDecode().decode(vae, samples)


NODE_CLASS_MAPPINGS = {
    "Wan22NativeBranch": Wan22NativeBranch,
    "Wan22NativeLoRA": Wan22NativeLoRA,
    "Wan22OffloadedDecode": Wan22OffloadedDecode,
}
