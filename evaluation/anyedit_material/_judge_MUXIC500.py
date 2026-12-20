"""Project the material Judge's image patches on CPU before BF16 attention."""

import ctypes
import runpy

import torch
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VisionPatchEmbed

project = ctypes.CDLL("/opt/tianyi/qwen-material/project.so").project
project.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
project.restype = None


def project_patches(self, hidden_states):
    weight = self.proj.weight.detach().cpu().float().contiguous()
    patches = hidden_states.reshape(-1, weight[0].numel())
    pixels = patches.to(device="cpu", dtype=torch.bfloat16).float().contiguous()
    output = torch.empty((len(pixels), len(weight)), device="cpu", dtype=torch.float32)
    project(pixels.data_ptr(), weight.data_ptr(), output.data_ptr(), len(pixels))
    return output.bfloat16().to(hidden_states.device)


if __name__ == "__main__":
    Qwen2_5_VisionPatchEmbed.forward = project_patches
    runpy.run_module("evaluation.imgedit._judge", run_name="__main__")
