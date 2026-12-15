"""Generate video with SkyReels V2 DF 14B 540p on MLU590."""

from functools import partial
from pathlib import Path

from diffusers import SkyReelsV2DiffusionForcingPipeline

from tianyi.models.video_diffusion import run_cli, write_truncated_video
from tianyi.platforms.MLU_590.skyreels_diffusers import load_pipeline

if __name__ == "__main__":
    run_cli(
        partial(
            load_pipeline,
            pipeline=SkyReelsV2DiffusionForcingPipeline,
            blocks=1,
            stream=True,
        ),
        Path(__file__).resolve().parents[3]
        / "models"
        / "skyreels_v2_df_14b_540p"
        / "config.json",
        save_video=write_truncated_video,
    )
