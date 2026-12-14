"""Edit an image with QuantStack Qwen-Image-Edit-2509 Q6_K on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.platforms.MLU_590.comfy_ltx import prepare_gguf_server

if __name__ == "__main__":
    run_image_workflow(
        Path(__file__).resolve().parents[3]
        / "models/quantstack_qwen_image_edit_2509_gguf",
        __doc__,
        prepare_adapter=prepare_gguf_server,
        image_node="4",
        prompt_node="5",
        prompt_key="prompt",
        seed_nodes=("10",),
        seed_field="seed",
        save_node="12",
    )
