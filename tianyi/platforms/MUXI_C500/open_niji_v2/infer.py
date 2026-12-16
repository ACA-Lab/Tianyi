"""Generate images with OpenNiji V2 on MetaX C500."""

from copy import deepcopy
from pathlib import Path

import torch

from tianyi.models.open_niji_v2 import infer


def use_fp32_decode(vae):
    decode = deepcopy(vae).float().eval().decode

    def decode_latents(latents, *args, **kwargs):
        with torch.autocast(latents.device.type, enabled=False):
            (pixels,) = decode(latents.float(), *args, **kwargs)
        return (pixels.half(),)

    vae.decode = decode_latents


def load_pipeline(config):
    pipe = infer.load_single_file(config, scheduler_class=infer.DDIMScheduler)
    use_fp32_decode(pipe.vae)
    return pipe


if __name__ == "__main__":
    infer.run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
