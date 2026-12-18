"""Run both AnimeGen Q6_K experts on one MLU590."""

from functools import partial

from tianyi.models.ltxv_webp import encode_webp
from tianyi.platforms.MLU_590.wan_gguf import run

if __name__ == "__main__":
    run(
        "animegen_t2v_q6_k",
        __doc__,
        prompt_node="5",
        server_module="tianyi.platforms.MLU_590.animegen_t2v_q6_k.server",
        server_args=(
            "--fp16-unet",
            "--fp16-text-enc",
            "--bf16-vae",
            "--use-pytorch-cross-attention",
            "--async-offload",
            "1",
            "--reserve-vram",
            "4",
            "--disable-cuda-malloc",
            "--disable-smart-memory",
            "--disable-dynamic-vram",
        ),
        seed_nodes=("10",),
        save_node="13",
        encode=partial(encode_webp, fps=16),
    )
