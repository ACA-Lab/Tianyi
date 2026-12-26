"""Edit a reference image with FLUX.2 Klein 9B KV FP8 on MetaX C500."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.models.flux2_klein_kv_9b_fp8_edit import infer

if __name__ == "__main__":
    run_image_workflow(
        Path(infer.__file__).parent,
        __doc__,
        image_node="42",
        prompt_node="6",
        seed_nodes=("25",),
        save_node="9",
        copy_input=True,
        extra_server_args=("--disable-dynamic-vram", "--disable-all-custom-nodes"),
    )
