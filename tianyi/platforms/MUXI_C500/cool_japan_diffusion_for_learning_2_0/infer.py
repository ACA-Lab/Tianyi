"""Run Cool Japan Diffusion for Learning 2.0 on MetaX C500."""

from pathlib import Path

import torch

from tianyi.models.cool_japan_diffusion_for_learning_2_0 import infer
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    pipe = infer.load_pipeline(config)
    pipe.text_encoder.set_attn_implementation("eager")
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
