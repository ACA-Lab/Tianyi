"""Generate images with Chroma2 Kaleidoscope on MetaX C500."""

from pathlib import Path

from tianyi.models.chroma2_kaleidoscope import infer
from tianyi.models.comfy_video import run_text_workflow

if __name__ == "__main__":
    run_text_workflow(
        Path(infer.__file__).parent,
        "6",
        __doc__,
        seed_nodes=("25",),
        seed_field="noise_seed",
        save_node="9",
        output_prefix="image",
        extra_server_args=("--disable-all-custom-nodes",),
    )
