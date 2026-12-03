"""Edit an RGB reference with the 4B NVFP4 FLUX.2 Klein ComfyUI workflow."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow

if __name__ == "__main__":
    run_image_workflow(
        Path(__file__).resolve().parent,
        __doc__,
        image_node="56",
        prompt_node="6",
        seed_nodes=("25",),
        save_node="9",
        copy_input=True,
    )
