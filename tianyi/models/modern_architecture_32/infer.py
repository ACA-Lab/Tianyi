"""Generate 32 × 32 architecture images with the published DDPM."""

from pathlib import Path

import torch

from tianyi.models.unconditional_ddpm import run_cli


@torch.inference_mode()
def main(*, device="cuda"):
    if device == "cuda":
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
    run_cli(Path(__file__).with_name("config.json"), device=device)


if __name__ == "__main__":
    main()
