"""Generate videos with MoviiGen1.1 Q4_K_M on MLU590."""

from functools import partial

from tianyi.models.ltxv_webp import encode_webp_h264
from tianyi.platforms.MLU_590.wan_gguf import run

FFMPEG = "/opt/tianyi/video-encoder/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2"

if __name__ == "__main__":
    run(
        "moviigen_1_1_q4_k_m",
        __doc__,
        seed_nodes=("8",),
        seed_field="seed",
        save_node="10",
        encode=partial(
            encode_webp_h264,
            fps=16,
            preset="fast",
            faststart=True,
            ffmpeg=FFMPEG,
        ),
        server_module="tianyi.platforms.MLU_590.moviigen_1_1_q4_k_m.server",
    )
