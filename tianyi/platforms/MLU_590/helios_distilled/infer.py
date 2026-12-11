"""Generate a video with Helios-Distilled on MLU590."""

from pathlib import Path

from tianyi.models.video_diffusion import run_cli, write_truncated_video
from tianyi.platforms.MLU_590.helios_pyramid import inference, load_pipeline

CONFIG = Path(__file__).resolve().parents[3] / "models/helios_distilled/config.json"

if __name__ == "__main__":
    run_cli(
        load_pipeline,
        CONFIG,
        save_video=write_truncated_video,
        placement_override="resident",
        resident_device="mlu:0",
        inference_context=inference,
    )
