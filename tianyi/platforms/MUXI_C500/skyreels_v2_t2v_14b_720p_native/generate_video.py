"""Run one SkyReels 720P worker with block offload on C500."""

from tianyi.platforms.MUXI_C500.skyreels_v2_df_14b_540p_native.generate_video_df import (
    run_worker,
)

if __name__ == "__main__":
    run_worker("/opt/tianyi/skyreels-t2v-offload/generate_video.py", query_size=512)
