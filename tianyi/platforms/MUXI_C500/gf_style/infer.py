"""Generate images with Gf_style on MetaX C500."""

from pathlib import Path

import torch

from tianyi.models.gf_style import infer


def load_pipeline(config):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    return infer.load_pipeline(config)


if __name__ == "__main__":
    infer.run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
