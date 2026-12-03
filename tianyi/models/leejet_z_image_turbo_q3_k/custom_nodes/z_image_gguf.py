"""Load the Leejet Z-Image GGUF with its two padding vectors as rows."""

import sys

import comfy.sd
import folder_paths
import nodes
import torch


class ZImageGGUF:
    RETURN_TYPES = ("MODEL",)
    FUNCTION = "load"
    CATEGORY = "loaders"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"unet_name": (folder_paths.get_filename_list("unet_gguf"),)}
        }

    def load(self, unet_name):
        plugin = sys.modules[nodes.NODE_CLASS_MAPPINGS["UnetLoaderGGUF"].__module__]
        path = folder_paths.get_full_path_or_raise("diffusion_models", unet_name)
        weights, extra = plugin.gguf_sd_loader(path)
        for name in ("x_pad_token", "cap_pad_token"):
            weights[name] = weights[name].as_subclass(torch.Tensor).reshape(1, 3840)
        ops = plugin.GGMLOps()
        model = comfy.sd.load_diffusion_model_state_dict(
            weights,
            model_options={"custom_operations": ops},
            metadata=extra.get("metadata", {}),
        )
        model = plugin.GGUFModelPatcher.clone(model)
        model.patch_on_device = None
        return (model,)


NODE_CLASS_MAPPINGS = {"TianyiZImageGGUF": ZImageGGUF}
