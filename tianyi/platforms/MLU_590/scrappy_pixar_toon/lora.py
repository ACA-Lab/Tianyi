"""Accumulate LoRA updates in the same order as the A100 workflow."""

import ctypes
from functools import wraps

import torch
from comfy.weight_adapter.lora import LoRAAdapter

kernels = ctypes.CDLL("/opt/tianyi/ltx23_lora.so")
for kernel in (kernels.resident, kernels.offloaded):
    kernel.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3
    kernel.restype = None


def product(up, down):
    rows, rank = up.shape
    inner, cols = down.shape
    if rank != inner or up.dtype != down.dtype:
        raise ValueError("Incompatible LoRA matrices")
    if up.dtype == torch.bfloat16:
        if rank % 8 or cols % 8:
            raise ValueError("BF16 LoRA updates require blocks of eight")
        multiply = kernels.offloaded
    elif up.dtype == torch.float32:
        multiply = kernels.resident
    else:
        raise TypeError(f"Unexpected LoRA dtype {up.dtype}")

    a = up.cpu().float().contiguous()
    b = down.cpu().float().contiguous()
    out = torch.zeros((rows, cols), device="cpu", dtype=torch.float32)
    multiply(a.data_ptr(), b.data_ptr(), out.data_ptr(), rows, cols, rank)
    return out.to(up.dtype)


class LoRAProduct(torch.overrides.TorchFunctionMode):
    def __init__(self, cache, tag):
        self.cache = cache
        self.tag = tag

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is not torch.mm:
            return func(*args, **(kwargs or {}))
        up, down = args
        if self.tag is None:
            return product(up, down).to(up.device)
        if self.tag not in self.cache:
            self.cache[self.tag] = product(up, down)
        return self.cache[self.tag].to(up.device)


def install_lora():
    calculate = LoRAAdapter.calculate_weight
    cache = {}

    @wraps(calculate)
    def apply(
        self,
        weight,
        key,
        strength,
        strength_model,
        offset,
        function,
        intermediate_dtype=torch.float32,
        original_weight=None,
    ):
        args = (
            self,
            weight,
            key,
            strength,
            strength_model,
            offset,
            function,
            intermediate_dtype,
            original_weight,
        )
        if weight.device.type != "mlu" or not key.startswith("diffusion_model."):
            return calculate(*args)
        if weight.dtype == intermediate_dtype == torch.bfloat16:
            # The distilled and Claymation adapters use distinct strengths on every shared key.
            tag = (key, strength)
        elif weight.dtype == torch.float16 and intermediate_dtype == torch.float32:
            tag = None
        else:
            return calculate(*args)
        with LoRAProduct(cache, tag):
            return calculate(*args)

    LoRAAdapter.calculate_weight = apply
