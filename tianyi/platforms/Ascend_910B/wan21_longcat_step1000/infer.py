from pathlib import Path

from tianyi.models.video_diffusion import run_cli, write_rounded_video
from tianyi.models.wan_longcat import load_pipeline
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    config = (
        Path(__file__).resolve().parents[3]
        / "models/wan21_longcat_step1000/config.json"
    )
    run_cli(load_pipeline, config, save_video=write_rounded_video, device="npu:0")
