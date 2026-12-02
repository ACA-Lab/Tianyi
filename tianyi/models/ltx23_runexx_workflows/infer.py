"""Animate a reference image with the RuneXX two-stage LTX-2.3 workflow."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_to_video

if __name__ == "__main__":
    run_image_to_video(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="167",
        prompt_node="352",
        prompt_key="value",
        seed_nodes=("114", "115"),
        save_node="140",
        output_key="gifs",
    )
