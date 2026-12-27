"""Run a Wan2.1 LongCat checkpoint with CPU offloading."""

from pathlib import Path

from tianyi.models.video_diffusion import run_cli, write_rounded_video
from tianyi.models.wan_longcat import load_pipeline
from tianyi.platforms.Ascend_910B.device import use_fp32


def main(name):
    use_fp32()
    config = Path(__file__).resolve().parents[2] / "models" / name / "config.json"
    run_cli(load_pipeline, config, save_video=write_rounded_video, device="npu:0")
