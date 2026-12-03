"""Generate video and audio with Singularity LTX-2.3 OmniCine V1."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow

if __name__ == "__main__":
    run_image_workflow(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="24",
        prompt_node="5",
        seed_nodes=("12",),
        save_node="21",
        copy_input=True,
    )
