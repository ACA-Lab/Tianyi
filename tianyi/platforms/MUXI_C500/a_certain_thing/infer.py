"""Generate images with A Certain Thing on MetaX C500."""

from functools import partial
from pathlib import Path

import torch

from tianyi.models.a_certain_thing import infer
from tianyi.platforms.MUXI_C500.open_niji_v2.infer import use_fp32_decode
from tianyi.platforms.MUXI_C500.pattern_diffusion.infer import clip_layer_norm


def load_pipeline(config):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    pipe = infer.load_pipeline(config)
    final_norm = pipe.text_encoder.text_model.final_layer_norm
    final_norm.forward = partial(clip_layer_norm, final_norm)
    use_fp32_decode(pipe.vae)
    return pipe


if __name__ == "__main__":
    infer.run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
