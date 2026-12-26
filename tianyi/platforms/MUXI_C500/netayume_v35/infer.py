"""Generate images with NetaYume v3.5 on C500."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.models.netayume_v35 import infer as reference

if __name__ == "__main__":
    run_text_workflow(
        Path(reference.__file__).parent,
        "2",
        __doc__,
        seed_nodes=("6",),
        seed_field="seed",
        save_node="8",
        output_prefix="image",
        extra_server_args=("--disable-dynamic-vram", "--bf16-unet"),
    )
