"""Generate video with LTX-2 Camera Control Dolly Left."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_to_video

if __name__ == "__main__":
    run_text_to_video(
        Path(__file__).resolve().parent,
        "6",
        __doc__,
        seed_nodes=("13", "22"),
        save_node="31",
    )
