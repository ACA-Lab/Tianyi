"""Animate a reference image with LTX-2 LoRA TEAR on MetaX C500."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow

MODEL_DIR = Path(__file__).resolve().parents[3] / "models/ltx2_lora_tear"

if __name__ == "__main__":
    run_image_workflow(
        MODEL_DIR,
        __doc__,
        image_node="24",
        prompt_node="5",
        copy_input=True,
        extra_server_args=(
            "--disable-dynamic-vram",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "LTXVideoDecode",
            "distill.py",
        ),
    )
