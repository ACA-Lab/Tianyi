"""Run the LTX-2 denoiser in BF16 and keep the VAE on CPU."""

import torch

from tianyi.platforms.MLU_590.comfy_z_image_server import run


def prepare_ltx():
    from comfy import model_management

    should_use_bf16 = model_management.should_use_bf16

    def prefer_bf16(device=None, *args, **kwargs):
        target = model_management.get_torch_device() if device is None else device
        if torch.device(target).type == "mlu":
            return True
        return should_use_bf16(device, *args, **kwargs)

    model_management.should_use_bf16 = prefer_bf16
    model_management.synchronize = torch.mlu.synchronize


if __name__ == "__main__":
    run(prepare_ltx)
