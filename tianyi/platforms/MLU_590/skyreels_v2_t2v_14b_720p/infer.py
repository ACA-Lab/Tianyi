"""Generate video with SkyReels V2 T2V 14B 720p on MLU590."""

from functools import partial
from pathlib import Path

from diffusers import SkyReelsV2Pipeline

from tianyi.models.video_diffusion import run_cli, write_rounded_video
from tianyi.platforms.MLU_590.skyreels_diffusers import load_pipeline

if __name__ == "__main__":
    run_cli(
        partial(load_pipeline, pipeline=SkyReelsV2Pipeline, blocks=8),
        Path(__file__).resolve().parents[3]
        / "models"
        / "skyreels_v2_t2v_14b_720p"
        / "config.json",
        save_video=write_rounded_video,
    )
