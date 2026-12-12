"""Generate a video with Wan2.2 Animate Q6_K on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_to_video
from tianyi.platforms.MLU_590.comfy_ltx import prepare_gguf_server

if __name__ == "__main__":
    run_image_to_video(
        Path(__file__).resolve().parents[3] / "models/wan22_animate_q6_k",
        __doc__,
        prepare_adapter=prepare_gguf_server,
        image_node="7",
        prompt_node="5",
        seed_nodes=("10",),
        seed_field="seed",
        save_node="13",
        restart_server=True,
        server_module="tianyi.platforms.MLU_590.wan_quantstack",
    )
