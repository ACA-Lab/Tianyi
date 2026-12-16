"""Generate LTX 2.3 video from an image using the 10Eros delta adapter."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_to_video
from tianyi.models.ltx_video import save_at_24fps

if __name__ == "__main__":
    run_image_to_video(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="7",
        prompt_node="4",
        encode=save_at_24fps,
    )
