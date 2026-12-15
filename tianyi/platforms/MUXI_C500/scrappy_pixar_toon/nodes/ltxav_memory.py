"""Match the A100 memory budget for LTX-2.3 audiovisual weights."""

from comfy.model_patcher import ModelPatcher

NODE_CLASS_MAPPINGS = {}
load = ModelPatcher.load
LTXAV_LIMIT = round(32804.05 * 1024**2)


def load_with_budget(
    self,
    device_to=None,
    lowvram_model_memory=0,
    force_patch_weights=False,
    full_load=False,
):
    if type(self.model).__name__ == "LTXAV":
        # The budget determines which LoRA weights are merged before sampling.
        lowvram_model_memory = (
            LTXAV_LIMIT if full_load else min(lowvram_model_memory, LTXAV_LIMIT)
        )
        full_load = False
    return load(self, device_to, lowvram_model_memory, force_patch_weights, full_load)


ModelPatcher.load = load_with_budget
