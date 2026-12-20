"""Apply the SD3 patch projection in pixel-major order before adding its bias."""

import ctypes

import torch

project = ctypes.CDLL("/opt/tianyi/hunyuan-video.so").project
project.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int]
project.restype = None


def install_projection(layer):
    # Sequential offload replaces the parameters with meta tensors after forward.
    weights = layer.weight.detach().cpu().permute(2, 3, 1, 0).reshape(64, -1).float()
    kernels = [part.contiguous() for part in weights.split(512, dim=1)]
    bias = layer.bias.detach().cpu()

    def project_patches(module, args, output):
        x = args[0].cpu().bfloat16()
        batch, _, height, width = x.shape
        patches = x.unfold(2, 2, 2).unfold(3, 2, 2).permute(0, 2, 3, 4, 5, 1)
        rows = patches.reshape(-1, 64).float().contiguous()
        blocks = []
        for kernel in kernels:
            block = torch.empty((len(rows), 512), dtype=torch.float32, device="cpu")
            project(rows.data_ptr(), kernel.data_ptr(), block.data_ptr(), len(rows))
            blocks.append(block.bfloat16())
        values = torch.cat(blocks, dim=1) + bias
        values = values.view(batch, height // 2, width // 2, -1).permute(0, 3, 1, 2)
        layout = (
            torch.channels_last
            if output.is_contiguous(memory_format=torch.channels_last)
            else torch.contiguous_format
        )
        return values.to(output.device, memory_format=layout)

    layer.register_forward_hook(project_patches)
