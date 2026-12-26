"""Edit an RGB image with Qwen-Image-Edit-2509-Fusion on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

MODEL = Path(__file__).resolve().parents[3] / "models/qwen_image_edit_2509_fusion"


if __name__ == "__main__":
    run_image_workflow(
        MODEL,
        __doc__,
        image_node="31",
        prompt_node="11",
        prompt_key="prompt",
        seed_nodes=("14",),
        seed_field="seed",
        save_node="46",
        prepare_adapter=headless_server,
        copy_input=True,
    )
