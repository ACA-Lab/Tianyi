"""Run Wan2.2 I2V A14B Lightning on MLU590."""

from pathlib import Path

from tianyi.models.video_diffusion import run_cli, write_rounded_video
from tianyi.models.wan22_i2v_lightning_a14b.infer import load_pipeline
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    models = Path(__file__).resolve().parents[3] / "models"
    run_cli(
        load_pipeline,
        models / "wan22_i2v_lightning_a14b" / "config.json",
        image_conditioned=True,
        save_video=write_rounded_video,
        offload_device="mlu:0",
    )
