"""Generate a new scene for a reference object on MLU590."""

from unittest.mock import patch

import torch

from tianyi.platforms.MLU_590.cuda_numpy_noise import normal_noise
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def subject_noise(seed):
    # The starting latent has its own generator. Both VAE samples share another.
    randn = torch.randn
    counters = iter((0, 0, 1))

    def draw(*args, **kwargs):
        native = randn(*args, **kwargs)
        noise = normal_noise(seed, next(counters), native.numel())
        return (
            torch.from_numpy(noise)
            .view(native.shape)
            .to(native.dtype)
            .to(native.device)
        )

    return draw


def main():
    prepare_runtime()
    import peft.tuners.lora.model as lora
    from diffusers.models.transformers import transformer_flux

    from tianyi.models.ominicontrol_subject.infer import (
        infer,
        load_pipeline,
        read_requests,
    )
    from tianyi.platforms.MLU_590.flux_rope import rotary_tables

    requests = read_requests()
    torch.set_num_threads(4)
    lora.is_bnb_available = lambda: False
    lora.is_bnb_4bit_available = lambda: False
    transformer_flux.get_1d_rotary_pos_embed = rotary_tables
    pipe = load_pipeline(device="mlu:0")
    for request in requests:
        with patch.object(torch, "randn", subject_noise(request["seed"])):
            infer(pipe, **request, device="mlu:0")


if __name__ == "__main__":
    main()
