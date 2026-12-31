from pathlib import Path

from tianyi.models.video_diffusion import run_cli, write_rounded_video
from tianyi.models.wan22_i2v_lightning_a14b.infer import load_pipeline
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.device import use_fp32

if __name__ == "__main__":
    use_fp32()
    config = (
        Path(__file__).resolve().parents[3]
        / "models/wan22_i2v_lightning_a14b/config.json"
    )
    with cpu_generator():
        run_cli(
            load_pipeline,
            config,
            image_conditioned=True,
            save_video=write_rounded_video,
            device="npu:0",
        )
