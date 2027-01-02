"""Generate images with KOALA 700M on MetaX C500."""

from pathlib import Path

import torch

from tianyi.models.koala_700m import infer
from tianyi.platforms.MUXI_C500._sdxl_projections import use_short_projections


def load_pipeline(config):
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(8)
    pipe = infer.load_pipeline(
        {**config, "load_options": {**config["load_options"], "add_watermarker": False}}
    )
    use_short_projections(pipe)
    return pipe


if __name__ == "__main__":
    infer.run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
