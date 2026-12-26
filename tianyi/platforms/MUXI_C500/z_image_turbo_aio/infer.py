"""Generate images with the two-stage Z-Image Turbo FP8 workflow on C500."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.models.z_image_turbo_aio import infer as reference

if __name__ == "__main__":
    run_text_workflow(
        Path(reference.__file__).parent,
        "2",
        __doc__,
        seed_nodes=("6", "8"),
        seed_field="seed",
        save_node="10",
        output_prefix="image",
        extra_server_args=("--disable-dynamic-vram",),
    )
