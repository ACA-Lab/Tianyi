"""Generate URSA-1.7B-FSQ320 clips on MLU590."""

import sys
from pathlib import Path


def main():
    for optional in ("deepspeed", "flash_attn", "transformer_engine", "xformers"):
        sys.modules[optional] = None

    import torch

    from tianyi.models.ursa import load_ursa
    from tianyi.models.video_diffusion import run_cli
    from tianyi.platforms.MLU_590.precision import set_precision

    torch.set_num_threads(8)
    set_precision()
    config = Path(__file__).resolve().parents[3] / "models/ursa_17b_fsq320/config.json"
    run_cli(load_ursa, config, resident_device="mlu:0", generator_device="mlu:0")


if __name__ == "__main__":
    main()
