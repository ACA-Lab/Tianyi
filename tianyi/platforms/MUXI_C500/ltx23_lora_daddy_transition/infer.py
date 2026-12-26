"""Animate a reference image with the LTX 2.3 transition LoRA on MetaX C500."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow

MODEL = Path(__file__).resolve().parents[3] / "models/ltx23_lora_daddy_transition"

if __name__ == "__main__":
    run_image_workflow(
        MODEL,
        __doc__,
        image_node="7",
        prompt_node="4",
        copy_input=True,
        extra_server_args=(
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "LTXVideoDecode",
        ),
    )
