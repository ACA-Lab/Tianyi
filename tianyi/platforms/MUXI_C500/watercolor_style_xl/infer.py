"""Generate watercolor images with SDXL on MetaX C500."""

from pathlib import Path

import torch

from tianyi.models.watercolor_style_xl import infer
from tianyi.platforms.MUXI_C500._sdxl_projections import use_lora_projections


def load_pipeline(config):
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    pipe = infer.load_pipeline(config)
    use_lora_projections(pipe)
    return pipe


if __name__ == "__main__":
    infer.run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
