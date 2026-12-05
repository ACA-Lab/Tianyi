"""Use the alpha recorded in the Wan motion LoRA's safetensors metadata."""

import comfy.lora
import comfy.lora_convert
import comfy.utils
import folder_paths
import torch


class WanMetadataAlphaLoRA:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "lora_name": (folder_paths.get_filename_list("loras"),),
                "strength_model": ("FLOAT", {"default": 1.0, "step": 0.05}),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    CATEGORY = "model/loaders"

    def apply(self, model, lora_name, strength_model):
        path = folder_paths.get_full_path_or_raise("loras", lora_name)
        state, metadata = comfy.utils.load_torch_file(
            path, safe_load=True, return_metadata=True
        )
        rank = int(metadata["ss_network_dim"])
        alpha = float(metadata["ss_network_alpha"])
        suffix = ".lora_A.weight"
        targets = [key.removesuffix(suffix) for key in state if key.endswith(suffix)]
        for target in targets:
            down = state[target + suffix]
            up = state[target + ".lora_B.weight"]
            if down.shape[0] != rank or up.shape[1] != rank:
                raise ValueError(f"LoRA rank does not match metadata for {target}")
            state[target + ".alpha"] = torch.tensor(alpha)

        key_map = comfy.lora.model_lora_keys_unet(model.model, {})
        patches = comfy.lora.load_lora(comfy.lora_convert.convert_lora(state), key_map)
        result = model.clone()
        attached = result.add_patches(patches, strength_model)
        if not targets or len(attached) != len(targets):
            raise ValueError(f"Attached {len(attached)} of {len(targets)} LoRA targets")
        result.set_attachments("lora_metadata", metadata)
        return (result,)


NODE_CLASS_MAPPINGS = {"WanMetadataAlphaLoRA": WanMetadataAlphaLoRA}
NODE_DISPLAY_NAME_MAPPINGS = {"WanMetadataAlphaLoRA": "Wan Metadata Alpha LoRA"}
