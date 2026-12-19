"""Run Cosmos3 Super text-to-image on MetaX C500."""

from unittest.mock import patch

import torch
from diffusers.pipelines.cosmos import pipeline_cosmos3_omni
from diffusers.utils.torch_utils import randn_tensor

from tianyi.models.cosmos3_super_t2i import infer
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MUXI_C500.pyramid_flow_sd3.noise import normal


def initial_noise(shape, *, generator, device, dtype):
    # Advance the device generator before applying A100 rounding to the draw.
    latent = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
    values = normal(generator.initial_seed(), latent.numel(), positive_zero=True)
    return latent.copy_(torch.from_numpy(values).to(dtype).view_as(latent))


def generate(pipeline, prompt, *, seed, **sampling):
    with patch.object(pipeline_cosmos3_omni, "randn_tensor", initial_noise):
        return infer.generate(pipeline, prompt, seed=seed, **sampling)


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    run_cli(
        infer.load_pipeline,
        infer.CONFIG,
        __doc__,
        generate=generate,
        allow_negative_prompt=True,
    )
