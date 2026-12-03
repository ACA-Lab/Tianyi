"""Load an LTX-2 GGUF and restore omitted audio/video connector weights."""

from importlib import import_module

import folder_paths
import nodes
import torch
from safetensors import safe_open


class LTX2GGUFWithConnectors:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "unet_name": (folder_paths.get_filename_list("unet_gguf"),),
                "connector_name": (folder_paths.get_filename_list("checkpoints"),),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "load"
    CATEGORY = "loaders"

    @torch.no_grad()
    def load(self, unet_name, connector_name):
        loader = nodes.NODE_CLASS_MAPPINGS["UnetLoaderGGUF"]
        model = loader().load_unet(unet_name)[0]
        path = folder_paths.get_full_path_or_raise("unet_gguf", unet_name)
        gguf_state, _ = import_module(loader.__module__).gguf_sd_loader(path)
        loaded = model.model.model_config.process_unet_state_dict(gguf_state)
        parameters = dict(model.model.diffusion_model.named_parameters())
        missing = parameters.keys() - loaded.keys()
        connector_path = folder_paths.get_full_path_or_raise(
            "checkpoints", connector_name
        )
        with safe_open(connector_path, framework="pt", device="cpu") as checkpoint:
            for key in sorted(missing):
                if not key.startswith(
                    ("audio_embeddings_connector.", "video_embeddings_connector.")
                ):
                    raise ValueError(
                        f"Missing transformer weight in {unet_name}: {key}"
                    )
                target = parameters[key]
                value = checkpoint.get_tensor(f"model.diffusion_model.{key}")
                if value.ndim == 2 and target.shape == value.T.shape:
                    value = value.T.contiguous()
                target.copy_(value.to(target))
        return (model,)


NODE_CLASS_MAPPINGS = {"LTX2GGUFWithConnectors": LTX2GGUFWithConnectors}
