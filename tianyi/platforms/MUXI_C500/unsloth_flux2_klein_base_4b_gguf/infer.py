"""Edit a reference image with Unsloth FLUX.2 Klein Base 4B GGUF on MetaX C500."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.models.unsloth_flux2_klein_base_4b_gguf import infer

if __name__ == "__main__":
    run_image_workflow(
        Path(infer.__file__).resolve().parent,
        __doc__,
        image_node="76",
        prompt_node="74",
        seed_nodes=("73",),
        save_node="9",
        copy_input=True,
        server_args=[
            "--disable-cuda-malloc",
            "--reserve-vram",
            "2",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "ComfyUI-GGUF",
        ],
    )
