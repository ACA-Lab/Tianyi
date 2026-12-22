"""Match the Torch 2.6 FP16 normalization used by SD 3.5 on A100."""

from struct import pack, unpack

import torch

from tianyi.platforms.MLU_590.comfy_z_image_server import run


def prepare():
    from comfy import model_management
    from comfy.ldm.modules.diffusionmodules.mmdit import RMSNorm

    forward = RMSNorm.forward

    def normalize(self, x):
        if x.device.type != "mlu" or x.dtype != torch.float16:
            return forward(self, x)

        # Round epsilon to the input dtype, then compute the reduction in FP32.
        eps = unpack("e", pack("e", self.eps))[0]
        value = x.float()
        scale = torch.rsqrt(value.square().mean(-1, keepdim=True) + eps)
        output = (value * scale).half()
        if self.weight is None:
            return output
        weight = model_management.cast_to(self.weight, dtype=x.dtype, device=x.device)
        return output * weight

    RMSNorm.forward = normalize


if __name__ == "__main__":
    run(prepare)
