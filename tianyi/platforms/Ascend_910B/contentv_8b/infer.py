"""Generate a ContentV-8B clip on Ascend 910B."""

from pathlib import Path

from tianyi.models.contentv_8b import infer
from tianyi.models.video_diffusion import run_cli, write_rounded_video
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    config = Path(infer.__file__).with_name("config.json")
    run_cli(infer.load_pipeline, config, save_video=write_rounded_video, device="npu:0")
