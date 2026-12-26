"""Animate an image with the CogVideoX1.5 camera-motion LoRA on MLU590."""

from pathlib import Path

from tianyi.models.video_diffusion import run_cli
from tianyi.platforms.MLU_590.precision import set_precision
from tianyi.platforms.MLU_590.zai_cogvideox_15_5b_i2v.infer import load_pipeline

if __name__ == "__main__":
    set_precision()
    config = (
        Path(__file__).resolve().parents[3]
        / "models/cogvideox_camera_motion/config.json"
    )
    run_cli(load_pipeline, config, image_conditioned=True, offload_device="mlu:0")
