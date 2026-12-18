"""Generate Wan2.2 A14B videos on MetaX C500."""

import ctypes
from pathlib import Path

import torch

from tianyi.models.wan22_t2v_a14b import infer

# Register the same TorchAO weight transfer rule used by Wan VACE.
from tianyi.platforms.MUXI_C500.wan21_vace_14b.infer import (
    compatible_copy,  # noqa: F401
)

project = ctypes.CDLL("/opt/tianyi/wan22-patch.so").project
project.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2
project.restype = None


def project_patches(layer, inputs, output):
    patches = inputs[0].cpu().unfold(3, 2, 2).unfold(4, 2, 2)
    patches = patches.permute(0, 2, 3, 4, 5, 6, 1).reshape(-1, 64).contiguous().float()
    weights = layer.weight.cpu().permute(0, 2, 3, 4, 1).reshape(-1, 64)
    weights = weights.T.contiguous().float()
    bias = layer.bias.cpu()
    result = torch.empty_like(output, memory_format=torch.contiguous_format)
    tokens = result.flatten(2)[0].T
    for start in range(0, len(patches), 2048):
        block = patches[start : start + 2048]
        values = torch.empty(len(block), len(bias), dtype=torch.float32, device="cpu")
        project(block.data_ptr(), weights.data_ptr(), values.data_ptr(), *values.shape)
        # The convolution rounds to BF16 before adding the BF16 bias.
        tokens[start : start + len(block)].copy_(values.bfloat16() + bias)
    return result


class WanVideo:
    def __init__(self, config):
        self.pipe = infer.load_pipeline(config)

    def enable_model_cpu_offload(self):
        self.pipe.enable_model_cpu_offload()

    def __call__(self, **kwargs):
        # Only the first two high-noise calls use A100 patch accumulation.
        calls = 0

        def round_initial_patches(layer, inputs, output):
            nonlocal calls
            calls += 1
            if calls <= 2:
                return project_patches(layer, inputs, output)

        layer = self.pipe.transformer.patch_embedding
        with layer.register_forward_hook(round_initial_patches):
            return self.pipe(**kwargs)


if __name__ == "__main__":
    infer.run_cli(
        WanVideo,
        Path(infer.__file__).with_name("config.json"),
        save_video=infer.write_rounded_video,
    )
