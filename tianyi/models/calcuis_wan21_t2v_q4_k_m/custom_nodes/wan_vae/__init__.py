"""Load the publisher’s Wan VAE state dictionary with its model namespace."""

import comfy.sd
import comfy.utils
import folder_paths


class WanPrefixedVAELoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"vae_name": (folder_paths.get_filename_list("vae"),)}}

    RETURN_TYPES = ("VAE",)
    FUNCTION = "load"
    CATEGORY = "loaders"

    def load(self, vae_name):
        path = folder_paths.get_full_path_or_raise("vae", vae_name)
        state, metadata = comfy.utils.load_torch_file(path, return_metadata=True)
        state = comfy.utils.state_dict_prefix_replace(
            state, {"model.": ""}, filter_keys=True
        )
        vae = comfy.sd.VAE(sd=state, metadata=metadata)
        vae.throw_exception_if_invalid()
        return (vae,)


NODE_CLASS_MAPPINGS = {"WanPrefixedVAELoader": WanPrefixedVAELoader}
