"""Match the A100 rounding stream for Wan's FP8 LoRA updates."""

import ctypes

import comfy.float
import comfy.utils
import comfy_kitchen
import nodes
import torch

philox_bytes = ctypes.CDLL("/opt/tianyi/wan-fp8.so").philox_bytes
philox_bytes.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32]
philox_bytes.restype = None
round_weight = comfy.float.stochastic_rounding
lora_seeds = set()


class WanFP8LoRALoader(nodes.LoraLoaderModelOnly):
    def load_lora_model_only(self, model, lora_name, strength_model):
        (patched,) = super().load_lora_model_only(model, lora_name, strength_model)
        keys = patched.patches.keys() - model.patches.keys()
        lora_seeds.update(comfy.utils.string_to_seed(key) for key in keys)
        return (patched,)


def stochastic_rounding(value, dtype, seed=0):
    if seed not in lora_seeds or dtype not in (torch.float8_e4m3fn, torch.float8_e5m2):
        return round_weight(value, dtype, seed=seed)
    draws = torch.empty(value.shape, device="cpu", dtype=torch.uint8)
    philox_bytes(draws.data_ptr(), draws.numel(), seed)
    return comfy_kitchen.stochastic_rounding_fp8(value, draws.to(value.device), dtype)


comfy.float.stochastic_rounding = stochastic_rounding
NODE_CLASS_MAPPINGS = {"WanFP8LoRALoader": WanFP8LoRALoader}
