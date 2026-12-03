"""Load HiDream's four GGUF encoders with its original Llama vocabulary size."""

import sys

import comfy.model_management
import comfy.sd
import folder_paths
import nodes


class HiDreamGGUFEncoders:
    @classmethod
    def INPUT_TYPES(cls):
        files = nodes.NODE_CLASS_MAPPINGS["QuadrupleClipLoaderGGUF"].get_filename_list()
        return {"required": {f"clip_name{i}": (files,) for i in range(1, 5)}}

    RETURN_TYPES = ("CLIP",)
    FUNCTION = "load"
    CATEGORY = "loaders"

    def load(self, clip_name1, clip_name2, clip_name3, clip_name4):
        loader = nodes.NODE_CLASS_MAPPINGS["QuadrupleClipLoaderGGUF"]
        backend = sys.modules[loader.__module__]
        paths = [
            folder_paths.get_full_path_or_raise("clip", name)
            for name in (clip_name1, clip_name2, clip_name3, clip_name4)
        ]
        clip = comfy.sd.load_text_encoder_state_dicts(
            clip_type=backend.get_clip_type("hidream"),
            state_dicts=loader().load_data(paths),
            embedding_directory=folder_paths.get_folder_paths("embeddings"),
            model_options={
                "custom_operations": backend.GGMLOps,
                "initial_device": comfy.model_management.text_encoder_offload_device(),
                "vocab_size": 128320,
            },
        )
        clip.patcher = backend.GGUFModelPatcher.clone(clip.patcher)
        return (clip,)


NODE_CLASS_MAPPINGS = {"TianyiHiDreamGGUFEncoders": HiDreamGGUFEncoders}
