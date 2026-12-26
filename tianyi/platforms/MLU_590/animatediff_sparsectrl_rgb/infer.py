"""Animate a single RGB reference frame with SparseCtrl on MLU590."""

import json
from contextlib import contextmanager
from pathlib import Path
from types import MethodType

import torch

from tianyi.models.video_diffusion import run_cli
from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.group_norm import use_centered_group_norm
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def conv_with_bias(self, x):
    # The FP16 convolution rounds before the channel bias is added.
    return self._conv_forward(x, self.weight, None) + self.bias.view(1, -1, 1, 1)


def load_pipeline(config):
    from tianyi.models.animatediff_sparsectrl_rgb.infer import load_pipeline as load

    pipe = load(config)
    for model in (pipe.vae, pipe.controlnet, pipe.unet):
        use_centered_group_norm(model)
        for layer in model.modules():
            if type(layer) is torch.nn.Conv2d and layer.bias is not None:
                layer.forward = MethodType(conv_with_bias, layer)
    return pipe


@contextmanager
def posterior_noise(seed):
    from diffusers.models.autoencoders import vae

    # SparseCtrl draws once per image from a separate, continuous CUDA stream.
    original = vae.randn_tensor
    offset = 0

    def draw(shape, *, generator=None, device=None, dtype=None):
        nonlocal offset
        if generator is not None or device is None or device.type != "mlu":
            return original(shape, generator=generator, device=device, dtype=dtype)
        noise, offset = normal_noise(seed, shape.numel(), offset)
        return torch.from_numpy(noise).reshape(shape).to(dtype=dtype).to(device)

    vae.randn_tensor = draw
    try:
        yield
    finally:
        vae.randn_tensor = original


if __name__ == "__main__":
    prepare_runtime()
    from tianyi.models.animatediff_sparsectrl_rgb import infer

    config = Path(infer.__file__).with_name("config.json")
    with posterior_noise(json.loads(config.read_text())["posterior_seed"]):
        run_cli(
            load_pipeline,
            config,
            image_conditioned=True,
            prepare_condition=infer.conditioning_frames,
            placement_override="resident",
            resident_device="mlu:0",
        )
