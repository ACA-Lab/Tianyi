"""Generate images with Leejet Z-Image-Turbo Q3_K on MetaX C500."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.models.leejet_z_image_turbo_q3_k import infer

if __name__ == "__main__":
    run_text_workflow(
        Path(infer.__file__).resolve().parent,
        "4",
        __doc__,
        seed_nodes=("7",),
        seed_field="seed",
        save_node="9",
        output_prefix="image",
        server_args=("--reserve-vram", "4", "--force-fp16"),
    )
