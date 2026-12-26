"""Generate 40-frame Allegro clips on MetaX C500."""

from pathlib import Path

import torch

from tianyi.models import allegro_video
from tianyi.models.allegro_t2v_40x720p import infer
from tianyi.models.video_diffusion import run_cli


def sync_block(module, inputs, output):
    torch.cuda.synchronize()


def load_pipeline(config):
    pipe = allegro_video.load_pipeline(config)
    # The C500 run synchronizes after each of Allegro's 32 transformer blocks.
    for block in pipe.transformer.transformer_blocks:
        block.register_forward_hook(sync_block)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"))
