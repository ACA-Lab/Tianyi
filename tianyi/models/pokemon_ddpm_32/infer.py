"""Sample the original unconditional 32-pixel DDPM."""

from pathlib import Path

import torch

from tianyi.models.unconditional_ddpm import run_cli

if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    run_cli(Path(__file__).with_name("config.json"))
