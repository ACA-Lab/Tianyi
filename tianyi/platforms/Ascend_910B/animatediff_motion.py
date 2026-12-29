from functools import partial
from pathlib import Path

from tianyi.models.animatediff_motion import load_pipeline
from tianyi.models.video_diffusion import run_cli, write_video
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.device import use_fp32


def main(name, scheduler, save_video=write_video):
    use_fp32()
    config = Path(__file__).resolve().parents[2] / "models" / name / "config.json"
    with cpu_generator():
        run_cli(
            partial(load_pipeline, scheduler_class=scheduler),
            config,
            save_video=save_video,
            device="npu:0",
            placement_override="resident",
        )
