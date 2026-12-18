"""Generate a SkyReels-V2 540p video with Q4_K_M weights on MLU590."""

from functools import partial

from imageio_ffmpeg import get_ffmpeg_exe

from tianyi.models.ltxv_webp import encode_webp_h264
from tianyi.platforms.MLU_590.wan_gguf import run

if __name__ == "__main__":
    run(
        "skyreels_v2_t2v_540p_q4_k_m",
        __doc__,
        server_module="tianyi.platforms.MLU_590.skyreels_v2_t2v_540p_q4_k_m.server",
        server_args=(
            "--fp16-unet",
            "--fp16-text-enc",
            "--bf16-vae",
            "--use-pytorch-cross-attention",
            "--async-offload",
            "1",
            "--reserve-vram",
            "2",
            "--disable-cuda-malloc",
        ),
        seed_nodes=("8",),
        seed_field="seed",
        save_node="10",
        encode=partial(
            encode_webp_h264,
            fps=24,
            preset="fast",
            faststart=True,
            ffmpeg=get_ffmpeg_exe(),
        ),
    )
