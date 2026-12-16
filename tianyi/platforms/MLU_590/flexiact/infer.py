"""Animate a source image with FlexiAct's rotate checkpoint on MLU590."""

import json
import math
import sys
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch

from tianyi.models.video_diffusion import read_requests
from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.cogvideox_timesteps import set_time_projection
from tianyi.platforms.MLU_590.flexiact.resize import resize
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime
from tianyi.platforms.MLU_590.t5_projection import project

FREQUENCY_SHA256 = "45f76118a95820aae8c2470af111d0af1daa8cc6a3bd736ee6b67a80a561d997"


def clip_noise(seed):
    # The initial latent and VAE share a stream. DPM starts at offset zero.
    offsets = {False: 0, True: 0}

    def draw(*size, generator=None, device, dtype=None, layout=None):
        shape = size[0] if len(size) == 1 else size
        stream = generator is not None
        values, offsets[stream] = normal_noise(seed, math.prod(shape), offsets[stream])
        values += 0.0
        return torch.from_numpy(values).view(shape).to(dtype=dtype).to(device)

    return draw


def align_projections(pipe):
    set_time_projection(pipe.transformer.time_proj, FREQUENCY_SHA256)
    for block in pipe.text_encoder.encoder.block:
        attention = block.layer[0].SelfAttention
        for layer in (attention.q, attention.k, attention.v, attention.o):
            layer.forward = partial(project, layer, 1408)
        output = block.layer[1].DenseReluDense.wo
        output.forward = partial(project, output, 3456)


def main():
    requests = read_requests(__doc__, image_conditioned=True)
    sys.modules["apex.normalization"] = None
    sys.modules["bitsandbytes"] = None
    prepare_runtime()
    torch.set_num_threads(8)

    from diffusers.utils import export_to_video

    from scripts import utils
    from tianyi.models.flexiact import infer

    device = torch.device("mlu:0")
    config = json.loads(Path(infer.__file__).with_name("config.json").read_text())
    pipe = infer.load_pipeline(config, device=device)
    align_projections(pipe)
    for request in requests:
        with (
            patch.object(utils, "resize", resize),
            patch.object(torch, "randn", clip_noise(request["seed"])),
        ):
            frames, output = infer.generate(
                pipe, request, config["sampling"], device=device
            )
        export_to_video(frames, str(output), fps=config["fps"])


if __name__ == "__main__":
    main()
