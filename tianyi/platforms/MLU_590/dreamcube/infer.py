"""Generate the RGB and depth faces of a cubemap on MLU590."""

import diffusers.utils
import torch
from diffusers.utils import import_utils

from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.precision import set_precision

# This checkpoint uses the base pipeline without PEFT or xFormers.
import_utils._xformers_available = False
import_utils._peft_available = False
diffusers.utils.USE_PEFT_BACKEND = False

from tianyi.models.dreamcube import infer  # noqa: E402


def load_model():
    set_precision()
    return infer.load_model("mlu:0")


def generate(pipe, front, depth, prompts):
    # Only DDIM has a fixed generator. The VAE uses its default device generator.
    shape = (6, 8, 64, 64)
    noise, _ = normal_noise(infer.SEED, torch.Size(shape).numel())
    latents = torch.from_numpy(noise).view(shape).to(pipe.device)
    return infer.generate(pipe, front, depth, prompts, latents=latents)


if __name__ == "__main__":
    infer.main(load_model, generate)
