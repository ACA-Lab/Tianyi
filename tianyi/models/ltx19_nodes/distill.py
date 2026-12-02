"""Load the LTX-2 19B distilled LoRA for the denoiser and text encoder."""

import comfy.sd
import comfy.utils
import folder_paths


class CompleteLTX19BDistill:
    RETURN_TYPES = ("MODEL", "CLIP")
    FUNCTION = "load"
    CATEGORY = "loaders"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "lora_name": (folder_paths.get_filename_list("loras"),),
                "strength": ("FLOAT", {"default": 0.5}),
            }
        }

    def load(self, model, clip, lora_name, strength):
        path = folder_paths.get_full_path_or_raise("loras", lora_name)
        weights = comfy.utils.load_torch_file(path, safe_load=True)
        # ComfyUI registers the checkpoint's aggregate projection on the text encoder.
        for suffix in ("lora_A.weight", "lora_B.weight"):
            weights[f"text_encoders.text_embedding_projection.{suffix}"] = weights.pop(
                f"text_embedding_projection.aggregate_embed.{suffix}"
            )
        return comfy.sd.load_lora_for_models(model, clip, weights, strength, strength)


NODE_CLASS_MAPPINGS = {"CompleteLTX19BDistill": CompleteLTX19BDistill}
