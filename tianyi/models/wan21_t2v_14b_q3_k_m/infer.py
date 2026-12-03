"""Generate a video with Wan2.1 T2V 14B Q3_K_M."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_to_video

if __name__ == "__main__":
    run_text_to_video(
        Path(__file__).resolve().parent,
        "4",
        __doc__,
        seed_nodes=("8",),
        seed_field="seed",
        save_node="11",
    )
