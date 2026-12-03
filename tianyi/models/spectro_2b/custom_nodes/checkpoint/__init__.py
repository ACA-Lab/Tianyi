"""Load the model and decoder from the native Spectro checkpoint."""

import comfy.sd
import folder_paths


class SpectroCheckpointLoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"ckpt_name": (folder_paths.get_filename_list("checkpoints"),)}
        }

    RETURN_TYPES = ("MODEL", "VAE")
    FUNCTION = "load"
    CATEGORY = "loaders"

    def load(self, ckpt_name):
        path = folder_paths.get_full_path_or_raise("checkpoints", ckpt_name)
        model, _, vae, _ = comfy.sd.load_checkpoint_guess_config(
            path,
            output_vae=True,
            output_clip=False,
            embedding_directory=folder_paths.get_folder_paths("embeddings"),
        )
        return model, vae


NODE_CLASS_MAPPINGS = {"SpectroCheckpointLoader": SpectroCheckpointLoader}
