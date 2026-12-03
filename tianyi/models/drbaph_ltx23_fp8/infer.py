"""Generate video and audio with Drbaph LTX-2.3 FP8."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow

if __name__ == "__main__":
    run_image_workflow(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="269",
        prompt_node="319",
        prompt_key="value",
        seed_nodes=("277",),
        save_node="75",
    )
