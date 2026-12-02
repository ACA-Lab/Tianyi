"""Generate video with LTX 2.3 Multi-Reference Character Storyboard."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_to_video

if __name__ == "__main__":
    run_image_to_video(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="24",
        prompt_node="5",
        center_crop=(768, 512),
    )
