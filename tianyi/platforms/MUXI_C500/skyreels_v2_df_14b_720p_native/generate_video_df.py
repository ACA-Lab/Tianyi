"""Run one SkyReels diffusion forcing worker on C500."""

from tianyi.platforms.MUXI_C500.skyreels_v2_df_14b_540p_native.generate_video_df import (
    run_worker,
)

if __name__ == "__main__":
    run_worker("/opt/tianyi/skyreels-df-usp/generate_video_df.py", query_size=512)
