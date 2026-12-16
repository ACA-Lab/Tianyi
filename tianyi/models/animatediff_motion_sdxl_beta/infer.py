"""Generate video with Warvito's SDXL motion adapter."""

from pathlib import Path

import imageio.v2 as imageio
import numpy as np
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
    # Diffusers initializes the motion UNet's add_embedding layers at load time.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(config["initialization_seed"])
        return SDXLMotionPipeline.from_pretrained(
            base,
            motion_adapter=motion,
            torch_dtype=torch.float16,
            local_files_only=True,
        )


def write_rgb(frames, output, fps):
    with imageio.get_writer(
        output,
        fps=fps,
        codec="libx264rgb",
        pixelformat="rgb24",
        quality=None,
        macro_block_size=1,
        ffmpeg_params=["-crf", "0"],
    ) as writer:
        for frame in frames:
            writer.append_data(np.asarray(frame))


if __name__ == "__main__":
    run_cli(
        load_pipeline, Path(__file__).with_name("config.json"), save_video=write_rgb
    )
