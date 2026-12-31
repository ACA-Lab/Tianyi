"""Run VBVR-Wan2.2 on Ascend 910B."""

from pathlib import Path

from diffusers.utils import export_to_video

from tianyi.models.vbvr_wan22 import infer
from tianyi.models.video_diffusion import run_cli
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    config = Path(infer.__file__).with_name("config.json")
    with cpu_generator():
        run_cli(
            infer.load_pipeline,
            config,
            save_video=export_to_video,
            image_conditioned=True,
            device="npu:0",
        )
