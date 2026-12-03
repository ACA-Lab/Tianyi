"""Generate video and audio with LTX-2.3 Split Distilled."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow

if __name__ == "__main__":
    run_image_workflow(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="8",
        prompt_node="4",
        seed_nodes=("12",),
        save_node="21",
        copy_input=True,
    )
