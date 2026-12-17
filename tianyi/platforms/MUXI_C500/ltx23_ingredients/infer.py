"""Generate a video with audio from an LTX-2.3 Ingredients reference sheet on C500."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_to_video
from tianyi.models.ltx23_ingredients import infer

if __name__ == "__main__":
    run_image_to_video(
        Path(infer.__file__).parent,
        __doc__,
        image_node="24",
        prompt_node="5",
        prepare_image=infer.pad_reference,
    )
