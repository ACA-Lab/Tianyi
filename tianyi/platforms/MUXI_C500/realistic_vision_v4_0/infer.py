"""Generate images with Realistic Vision V4.0 on MetaX C500."""

from pathlib import Path

import torch

from tianyi.models.realistic_vision_v4_0 import infer as reference


def load_pipeline(config):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    return reference.load_pipeline(config)


if __name__ == "__main__":
    reference.run_cli(
        load_pipeline, Path(reference.__file__).with_name("config.json"), __doc__
    )
