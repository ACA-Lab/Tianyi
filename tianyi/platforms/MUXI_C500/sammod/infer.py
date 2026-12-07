"""Generate images with Sammod on MetaX C500."""

from pathlib import Path

import torch

from tianyi.models.sammod import infer

if __name__ == "__main__":
    torch.set_num_threads(4)
    infer.run_cli(
        infer.load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__
    )
