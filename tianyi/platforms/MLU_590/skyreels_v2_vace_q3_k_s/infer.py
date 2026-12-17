"""Generate a video with SkyReels V2 VACE Q3_K_S on MLU590."""

from functools import partial
from pathlib import Path

from tianyi.models.comfy_video import run_image_to_video
from tianyi.models.ltxv_webp import encode_webp
from tianyi.platforms.MLU_590.wan_quantstack import prepare_server


def prepare_vace(work, config):
    prepare_server(work, config)
    config["server_args"].extend(
        ("--disable-cuda-malloc", "--disable-smart-memory", "--async-offload", "1")
    )


if __name__ == "__main__":
    run_image_to_video(
        Path(__file__).resolve().parents[3] / "models/skyreels_v2_vace_q3_k_s",
        __doc__,
        image_node="6",
        prompt_node="4",
        seed_nodes=("9",),
        seed_field="seed",
        save_node="11",
        encode=partial(encode_webp, fps=16),
        prepare_adapter=prepare_vace,
        restart_server=True,
        server_module="tianyi.platforms.MLU_590.wan_quantstack",
    )
