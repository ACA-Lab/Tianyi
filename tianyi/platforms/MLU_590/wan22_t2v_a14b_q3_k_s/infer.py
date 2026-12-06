"""Generate Wan2.2 T2V A14B Q3_K_S videos on MLU590."""

from functools import partial

from tianyi.models.ltxv_webp import encode_webp_h264
from tianyi.platforms.MLU_590.wan_gguf import run

if __name__ == "__main__":
    run(
        "wan22_t2v_a14b_q3_k_s",
        __doc__,
        prompt_node="5",
        seed_nodes=("10", "11"),
        save_node="13",
        encode=partial(
            encode_webp_h264,
            fps=16,
            faststart=True,
            ffmpeg="/opt/tianyi/ffmpeg44/bin/ffmpeg",
        ),
    )
