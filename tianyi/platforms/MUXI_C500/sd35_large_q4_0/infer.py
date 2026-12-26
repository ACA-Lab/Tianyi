"""Generate images with Stable Diffusion 3.5 Large Q4_0 on two MetaX C500s."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.models.sd35_large_q4_0 import infer

if __name__ == "__main__":
    run_text_workflow(
        Path(infer.__file__).parent,
        "4",
        __doc__,
        seed_nodes=("7",),
        seed_field="seed",
        save_node="9",
        output_prefix="image",
        extra_server_args=(
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "ComfyUI-GGUF",
            "clip_device.py",
        ),
    )
