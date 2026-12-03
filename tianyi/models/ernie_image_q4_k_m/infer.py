"""Generate images with ERNIE-Image Q4_K_M."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow

if __name__ == "__main__":
    run_text_workflow(
        Path(__file__).resolve().parent,
        "raw_prompt",
        __doc__,
        prompt_key="value",
        seed_nodes=("70",),
        seed_field="seed",
        save_node="99",
        output_prefix="image",
    )
