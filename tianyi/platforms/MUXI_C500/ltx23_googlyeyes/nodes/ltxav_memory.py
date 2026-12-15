"""Keep the LTX audiovisual model within the A100 workflow's VRAM budget."""

import comfy.model_management as memory

NODE_CLASS_MAPPINGS = {}
model_load = memory.LoadedModel.model_load
first_load = True


def load_ltxav(self, lowvram_model_memory=0, force_patch_weights=False):
    global first_load
    if (
        str(self.device).startswith("cuda")
        and type(self.model.model).__name__ == "LTXAV"
    ):
        # The first clip has a different memory footprint from subsequent clips.
        limit_mib = 26715.10 if first_load else 26634.96
        first_load = False
        available = max(1, int(limit_mib * 1024**2) - self.model_loaded_memory())
        lowvram_model_memory = min(lowvram_model_memory or available, available)
    return model_load(self, lowvram_model_memory, force_patch_weights)


memory.LoadedModel.model_load = load_ltxav
