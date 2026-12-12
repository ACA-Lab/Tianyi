"""Generate a video with Wan2.2 Animate Q6_K."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_to_video

if __name__ == "__main__":
    run_image_to_video(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="7",
        prompt_node="5",
        seed_nodes=("10",),
        seed_field="seed",
        save_node="13",
        server_module="tianyi.models.wan_comfy_server",
    )
