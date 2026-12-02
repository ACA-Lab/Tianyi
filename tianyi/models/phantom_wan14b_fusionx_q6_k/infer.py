"""Generate video from a reference image with Phantom Wan 14B FusionX Q6_K."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_to_video

if __name__ == "__main__":
    run_image_to_video(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="4",
        prompt_node="5",
        seed_nodes=("9",),
        seed_field="seed",
        save_node="18",
        copy_input=True,
    )
