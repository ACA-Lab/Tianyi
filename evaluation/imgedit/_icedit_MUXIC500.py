"""Use the C500 patch projection for the ICEdit MoE ImgEdit judge."""

import runpy

import torch
import torch.nn.functional as F
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VisionPatchEmbed


def project_patches(self, hidden_states):
    weight = self.proj.weight.flatten(1)
    patches = hidden_states.reshape(-1, weight.shape[1])
    tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        with torch.autocast("cuda", enabled=False):
            pixels = F.linear(patches.float(), weight.float())
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32
    # Round the FP32 sum to nearest-even before the BF16 vision blocks.
    bits = pixels.contiguous().view(torch.int32)
    rounded = (bits + 32767 + ((bits >> 16) & 1)) >> 16
    return rounded.to(torch.int16).view(torch.bfloat16)


if __name__ == "__main__":
    Qwen2_5_VisionPatchEmbed.forward = project_patches
    runpy.run_module("evaluation.imgedit._judge", run_name="__main__")
