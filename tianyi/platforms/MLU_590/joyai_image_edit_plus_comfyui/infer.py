"""Edit an image with JoyAI Image Edit Plus on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

MODEL = Path(__file__).resolve().parents[3] / "models/joyai_image_edit_plus_comfyui"


if __name__ == "__main__":
    run_image_workflow(
        MODEL,
        __doc__,
        image_node="41",
        prompt_node="6",
        prompt_key="prompt",
        seed_nodes=("10",),
        seed_field="seed",
        save_node="9",
        prepare_adapter=headless_server,
    )
