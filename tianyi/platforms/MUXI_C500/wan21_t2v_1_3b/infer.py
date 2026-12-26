"""Generate Wan2.1 videos from expanded prompts on MetaX C500."""

from pathlib import Path

import torch
from diffusers.utils import export_to_video
from PIL import Image

from tianyi.models.video_diffusion import run_cli
from tianyi.models.wan_text_to_video import load_pipeline


def save_video(frames, path, fps):
    pixels = (frames * 255).astype("uint8")
    export_to_video([Image.fromarray(frame) for frame in pixels], path, fps=fps)


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    config = Path(__file__).parents[3] / "models/wan21_t2v_1_3b/config.json"
    run_cli(load_pipeline, config, save_video)
