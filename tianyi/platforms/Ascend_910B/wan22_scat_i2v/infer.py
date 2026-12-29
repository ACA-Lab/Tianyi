"""Run Wan2.2 Scat I2V on Ascend 910B."""

from pathlib import Path

from tianyi.models.video_diffusion import run_cli
from tianyi.models.wan22_scat_i2v import infer
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    config = Path(infer.__file__).with_name("config.json")
    with cpu_generator():
        run_cli(infer.load_pipeline, config, image_conditioned=True, device="npu:0")
