"""Run the Allegro transformer and tiled VAE on one Ascend 910B."""

from pathlib import Path

from tianyi.models.allegro_t2v_40x720p import infer
from tianyi.models.video_diffusion import run_cli
from tianyi.platforms.Ascend_910B.allegro_video import load_pipeline
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    config = Path(infer.__file__).with_name("config.json")
    with cpu_generator():
        run_cli(load_pipeline, config, device="npu:0", placement_override="resident")
