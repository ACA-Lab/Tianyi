"""Run Cool Japan Diffusion for Learning 2.0 on MetaX C500."""

from pathlib import Path

import torch

from tianyi.models.cool_japan_diffusion_for_learning_2_0 import infer
from tianyi.platforms.MUXI_C500._clip_attention import use_clip_attention
from tianyi.platforms.MUXI_C500._sd15_projections import load_tiled_pipeline


def load_pipeline(config):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    pipe = load_tiled_pipeline(config)
    pipe.text_encoder.set_attn_implementation("eager")
    use_clip_attention(pipe.text_encoder)
    return pipe


if __name__ == "__main__":
    infer.run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
