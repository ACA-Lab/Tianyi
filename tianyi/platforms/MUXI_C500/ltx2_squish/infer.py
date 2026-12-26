"""Animate a reference image with LTX-2 Squish on MetaX C500."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_to_video
from tianyi.models.ltx2_squish import infer

if __name__ == "__main__":
    run_image_to_video(
        Path(infer.__file__).parent,
        __doc__,
        image_node="24",
        prompt_node="5",
        copy_input=True,
        server_args=(),
    )
