"""Generate text-conditioned videos with the Wan 1.3B motion adapter."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_to_video

if __name__ == "__main__":
    run_text_to_video(
        Path(__file__).resolve().parent,
        "6",
        __doc__,
        seed_nodes=("9",),
        seed_field="seed",
        save_node="11",
        output_key="gifs",
        output_prefix="wan-motion",
    )
