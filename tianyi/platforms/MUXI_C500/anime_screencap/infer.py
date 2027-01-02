"""Generate images with the AnimeScreenCap embedding on MetaX C500."""

from functools import partial
from pathlib import Path

import diffusers.utils.import_utils as import_utils
import torch

from . import stem


def load_pipeline(config):
    from tianyi.models.anime_screencap import infer

    from . import layers

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    pipe = infer.load_pipeline(config)
    layers.encode_text(pipe.text_encoder.text_model)
    layers.install(pipe.unet)
    stem.install(pipe.unet)
    pipe.scheduler.step = partial(layers.ddim_step, pipe.scheduler)
    return pipe


if __name__ == "__main__":
    import_utils._flash_attn_available = False
    from tianyi.models.anime_screencap import infer

    infer.run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
