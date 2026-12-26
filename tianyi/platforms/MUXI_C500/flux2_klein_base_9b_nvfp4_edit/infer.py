"""Edit an image with FLUX.2 Klein Base 9B NVFP4 on MetaX C500."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow

MODEL = Path(__file__).parents[3] / "models/flux2_klein_base_9b_nvfp4_edit"

if __name__ == "__main__":
    run_image_workflow(
        MODEL,
        __doc__,
        image_node="76",
        prompt_node="74",
        seed_nodes=("73",),
        save_node="9",
        copy_input=True,
        server_args=(
            "--disable-cuda-malloc",
            "--async-offload",
            "1",
            "--disable-dynamic-vram",
            "--disable-all-custom-nodes",
        ),
    )
