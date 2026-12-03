"""Load the embedded LTXV transformer and VideoVAE0 from one checkpoint."""

import comfy.sd
import folder_paths


class LTX09Checkpoint:
    RETURN_TYPES = ("MODEL", "VAE")
    FUNCTION = "load"
    CATEGORY = "loaders"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"ckpt_name": (folder_paths.get_filename_list("checkpoints"),)}
        }

    def load(self, ckpt_name):
        model, _, vae, _ = comfy.sd.load_checkpoint_guess_config(
            folder_paths.get_full_path_or_raise("checkpoints", ckpt_name),
            output_vae=True,
            output_clip=False,
            embedding_directory=folder_paths.get_folder_paths("embeddings"),
        )
        return model, vae


NODE_CLASS_MAPPINGS = {"LTX09Checkpoint": LTX09Checkpoint}
