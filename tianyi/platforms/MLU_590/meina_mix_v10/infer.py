"""Generate images with MeinaMix V10 on MLU590."""

from functools import partial
from itertools import count
from pathlib import Path
from unittest.mock import patch

import torch

from tianyi.models.text_to_image import generate_image, run_cli
from tianyi.platforms.MLU_590.cuda_numpy_noise import normal_noise
from tianyi.platforms.MLU_590.group_norm import use_centered_group_norm
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def layer_norm(module, value):
    value32 = value.float()
    centered = value32 - value32.mean(-1, keepdim=True)
    variance = centered.square().mean(-1, keepdim=True)
    normalized = torch.rsqrt(variance + module.eps) * centered
    return (module.weight.float() * normalized + module.bias.float()).to(value.dtype)


def gelu(value):
    x = value.float()
    return (x * 0.5 * (1 + torch.erf(x * 0.7071067811865476))).to(value.dtype)


def load_pipeline(config):
    prepare_runtime()
    from diffusers.models.activations import GEGLU

    from tianyi.models.stable_diffusion import load_single_file
    from tianyi.platforms.MLU_590.kdpm2 import Scheduler

    torch.set_num_threads(4)
    pipe = load_single_file(config, device="mlu:0", scheduler_class=Scheduler)
    for model in (pipe.unet, pipe.vae):
        use_centered_group_norm(model, compensate=True)
    for model in (pipe.unet, pipe.text_encoder, pipe.vae):
        for module in model.modules():
            if isinstance(module, torch.nn.LayerNorm):
                module.forward = partial(layer_norm, module)
            elif isinstance(module, GEGLU):
                module.gelu = gelu
    return pipe


def generate(pipe, prompt, *, seed, **sampling):
    from diffusers.pipelines.stable_diffusion import pipeline_stable_diffusion
    from diffusers.schedulers import scheduling_k_dpm_2_ancestral_discrete as kdpm2

    # The initial latent and the 19 ancestral draws share one Philox stream.
    counter = count()
    randn = kdpm2.randn_tensor

    def draw(*args, **kwargs):
        native = randn(*args, **kwargs)
        noise = normal_noise(seed, next(counter), native.numel(), round_words=True)
        return torch.from_numpy(noise).reshape(native.shape).half().to(native.device)

    with (
        patch.object(pipeline_stable_diffusion, "randn_tensor", draw),
        patch.object(kdpm2, "randn_tensor", draw),
    ):
        return generate_image(pipe, prompt, seed=seed, **sampling)


if __name__ == "__main__":
    config = Path(__file__).resolve().parents[3] / "models/meina_mix_v10/config.json"
    run_cli(
        load_pipeline,
        config,
        __doc__,
        generate=generate,
        sampling_overrides={"generator_device": "mlu:0"},
    )
