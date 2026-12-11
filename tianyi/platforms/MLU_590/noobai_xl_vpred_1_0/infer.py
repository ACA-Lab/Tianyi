"""Generate images with NoobAI XL V-Pred 1.0 on MLU590."""

import sys
from pathlib import Path

from tianyi.models.text_to_image import run_cli

CONFIG = Path(__file__).resolve().parents[3] / "models/noobai_xl_vpred_1_0/config.json"


def load_mlu_pipeline(config):
    for module in (
        "deepspeed",
        "xformers",
        "transformer_engine",
        "bitsandbytes",
        "apex",
    ):
        sys.modules[module] = None

    import torch
    import torch_mlu  # noqa: F401
    from diffusers import EulerDiscreteScheduler

    from tianyi.models.stable_diffusion_xl import load_pipeline

    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True
    pipe = load_pipeline(config, device="cpu")
    pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config)
    return pipe.to("mlu:0")


if __name__ == "__main__":
    run_cli(load_mlu_pipeline, CONFIG, __doc__)
