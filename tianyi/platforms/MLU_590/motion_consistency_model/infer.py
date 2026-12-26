"""Generate four-step ModelScope clips with the MCM adapter on MLU590."""

from pathlib import Path

from tianyi.models.video_diffusion import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime

if __name__ == "__main__":
    prepare_runtime()
    from tianyi.models.motion_consistency_model.infer import load_pipeline

    config = (
        Path(__file__).resolve().parents[3]
        / "models/motion_consistency_model/config.json"
    )
    run_cli(load_pipeline, config, offload_device="mlu:0")
