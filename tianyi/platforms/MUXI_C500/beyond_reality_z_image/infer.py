"""Generate images with Beyond Reality Super Z-Image 3.0 BF16 on MetaX C500."""

from pathlib import Path

from tianyi.models.beyond_reality_z_image import infer
from tianyi.models.comfy_video import run_text_workflow

if __name__ == "__main__":
    run_text_workflow(
        Path(infer.__file__).parent,
        "4",
        __doc__,
        seed_nodes=("8",),
        seed_field="seed",
        save_node="10",
        output_prefix="image",
        extra_server_args=(
            "--disable-all-custom-nodes",
            "--disable-dynamic-vram",
            "--front-end-root",
            "/opt/tianyi/comfyui/comfyui_frontend_package/static",
        ),
    )
