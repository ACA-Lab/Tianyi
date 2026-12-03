"""Generate a video with Spectro-2B."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.models.png_video import encode_frames

if __name__ == "__main__":
    run_text_workflow(
        Path(__file__).resolve().parent,
        "4",
        __doc__,
        seed_nodes=("7",),
        save_node="9",
        encode=encode_frames,
    )
