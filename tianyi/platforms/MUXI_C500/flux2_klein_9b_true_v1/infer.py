"""Edit a photo with FLUX.2 Klein 9B True V1 on MetaX C500."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.models.flux2_klein_9b_true_v1 import infer

if __name__ == "__main__":
    run_image_workflow(
        Path(infer.__file__).resolve().parent,
        __doc__,
        image_node="76",
        prompt_node="75:74",
        prompt_key="text",
        seed_nodes=("75:64",),
        seed_field="noise_seed",
        save_node="9",
        extra_server_args=(
            "--disable-cuda-malloc",
            "--disable-smart-memory",
            "--async-offload",
            "1",
            "--reserve-vram",
            "8",
            "--disable-dynamic-vram",
        ),
    )
