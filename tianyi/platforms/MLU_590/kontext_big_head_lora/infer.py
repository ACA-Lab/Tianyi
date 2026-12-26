"""Apply Kontext Big Head LoRA through ComfyUI on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

MODEL = Path(__file__).resolve().parents[3] / "models/kontext_big_head_lora"


if __name__ == "__main__":
    run_image_workflow(
        MODEL,
        __doc__,
        image_node="5",
        prompt_node="8",
        prepare_adapter=headless_server,
        copy_input=True,
        seed_nodes=("14",),
        seed_field="seed",
        save_node="16",
    )
