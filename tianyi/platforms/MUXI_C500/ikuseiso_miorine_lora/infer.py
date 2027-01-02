"""Run ikuseiso's Miorine Rembran LoRA on MetaX C500."""

import torch

from tianyi.models.ikuseiso_miorine_lora import infer
from tianyi.platforms.MUXI_C500._sd15_projections import use_lora_projections


def load_pipeline(config):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    pipe = infer.load_pipeline(config)
    use_lora_projections(pipe.unet)
    return pipe


if __name__ == "__main__":
    infer.run_cli(load_pipeline, infer.CONFIG, __doc__)
