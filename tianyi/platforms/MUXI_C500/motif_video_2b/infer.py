"""Generate Motif-Video 2B clips with the native BF16 pipeline on MetaX C500."""

from pathlib import Path

import torch

from tianyi.models.motif_video import load_pipeline
from tianyi.models.video_diffusion import run_cli

if __name__ == "__main__":
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    run_cli(
        load_pipeline,
        Path(__file__).resolve().parents[3] / "models/motif_video_2b/config.json",
    )
