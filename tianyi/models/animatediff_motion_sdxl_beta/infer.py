"""Generate video with Warvito's SDXL motion adapter."""

from pathlib import Path

import torch
from diffusers import AnimateDiffSDXLPipeline, MotionAdapter

from tianyi.models.modelscope_files import download_files
from tianyi.models.video_diffusion import run_cli


class SDXLMotionPipeline(AnimateDiffSDXLPipeline):
    def upcast_vae(self):
        # SDXL's group norms need the full decoder in FP32.
        self.vae.float()


def load_pipeline(config):
    motion = MotionAdapter.from_pretrained(
        **config["motion"], torch_dtype=torch.float16, variant="fp16"
    )
    base = download_files(**config["base"])
    return SDXLMotionPipeline.from_pretrained(
        base, motion_adapter=motion, torch_dtype=torch.float16, local_files_only=True
    )


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"))
