"""Generate CogVideoX Disney videos on MetaX C500."""

from pathlib import Path
from unittest.mock import patch

import torch
from diffusers.pipelines.cogvideo import pipeline_cogvideox
from diffusers.utils import export_to_video

from tianyi.models.cogvideox_disney_3000 import infer
from tianyi.models.video_diffusion import load_cogvideox, run_cli
from tianyi.platforms.MUXI_C500.cogvideox_disney_3000.attention import chunk_queries
from tianyi.platforms.MUXI_C500.cogvideox_disney_3000.noise import first_noise

native_randn = pipeline_cogvideox.randn_tensor


def load_pipeline(config):
    pipe = load_cogvideox(config)
    chunk_queries(pipe.transformer)
    return pipe


def randn(shape, generator=None, device=None, dtype=None, layout=None):
    native_randn(shape, generator=generator, device=device, dtype=dtype, layout=layout)
    return first_noise(generator.initial_seed(), shape, dtype, device)


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    with patch.object(pipeline_cogvideox, "randn_tensor", randn):
        run_cli(
            load_pipeline,
            Path(infer.__file__).with_name("config.json"),
            export_to_video,
        )
