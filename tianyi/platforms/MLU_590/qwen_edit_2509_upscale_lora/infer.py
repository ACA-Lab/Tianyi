"""Run Qwen Edit 2509 Upscale LoRA on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.platforms.MLU_590.comfy_ltx import prepare_gguf_server

MODEL = Path(__file__).resolve().parents[3] / "models/qwen_edit_2509_upscale_lora"


def prepare_server(work, config):
    prepare_gguf_server(work, config)
    config["server_args"].extend(
        ("--reserve-vram", "3", "--disable-cuda-malloc", "--async-offload", "1")
    )


if __name__ == "__main__":
    run_image_workflow(
        MODEL,
        __doc__,
        image_node="4",
        prompt_node="7",
        prompt_key="prompt",
        seed_nodes=("14",),
        seed_field="seed",
        save_node="16",
        prepare_adapter=prepare_server,
        server_module="tianyi.platforms.MLU_590.qwen_edit_2509_upscale_lora.server",
    )
