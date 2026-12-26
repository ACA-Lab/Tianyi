"""Generate a video with Wan2.1 FusionX VACE FP8 on MLU590."""

from functools import partial
from pathlib import Path

from tianyi.models.comfy_video import run_image_to_video
from tianyi.models.ltxv_webp import encode_webp
from tianyi.platforms.MLU_590.comfy_ltx import prepare_native_server


def prepare(work, config):
    prepare_native_server(work, config)
    config["server_args"].extend(
        (
            "--reserve-vram",
            "4",
            "--disable-cuda-malloc",
            "--disable-smart-memory",
            "--async-offload",
            "1",
            "--disable-dynamic-vram",
        )
    )


if __name__ == "__main__":
    run_image_to_video(
        Path(__file__).resolve().parents[3] / "models/wan21_fusionx_vace_fp8",
        __doc__,
        prepare_adapter=prepare,
        image_node="6",
        prompt_node="4",
        seed_nodes=("9",),
        seed_field="seed",
        save_node="11",
        encode=partial(encode_webp, fps=16),
        restart_server=True,
        server_module="tianyi.platforms.MLU_590.wan_quantstack",
    )
