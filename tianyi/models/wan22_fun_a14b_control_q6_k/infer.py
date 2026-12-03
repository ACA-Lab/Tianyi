"""Generate a video from a driving clip, a reference image and a prompt."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_to_video

if __name__ == "__main__":
    run_image_to_video(
        Path(__file__).resolve().parent,
        __doc__,
        copy_input=True,
        image_node="7",
        control_node="15",
        prompt_node="5",
        seed_nodes=("10",),
        save_node="14",
    )
