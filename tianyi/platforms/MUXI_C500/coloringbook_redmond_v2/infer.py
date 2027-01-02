"""Generate coloring book illustrations with ColoringBookRedmond V2 on MetaX C500."""

from pathlib import Path

import torch
from peft.tuners.lora import model as lora

from tianyi.models.coloringbook_redmond_v2 import infer
from tianyi.platforms.MUXI_C500._sdxl_projections import use_lora_projections

from .sampling import install_noise, install_scheduler


def load_pipeline(config):
    lora.is_bnb_available = lambda: False
    lora.is_bnb_4bit_available = lambda: False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    pipe = infer.load_pipeline(config)
    install_scheduler(pipe.scheduler)
    install_noise(pipe)
    use_lora_projections(pipe)
    return pipe


if __name__ == "__main__":
    infer.run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
