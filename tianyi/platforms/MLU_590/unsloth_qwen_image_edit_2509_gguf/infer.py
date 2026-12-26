"""Edit images with Unsloth Qwen-Image-Edit-2509 Q4_K_M on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

MODEL = Path(__file__).resolve().parents[3] / "models/unsloth_qwen_image_edit_2509_gguf"
GGUF_NODE = Path("/opt/tianyi/ltx-distilled-gguf/custom_nodes/GGUF")


def prepare_server(work, config):
    nodes = work / "custom_nodes"
    nodes.mkdir()
    (nodes / "ComfyUI-GGUF").symlink_to(GGUF_NODE, target_is_directory=True)
    config["server_args"].extend(
        (
            "--base-directory",
            work,
            "--bf16-vae",
            "--fp16-text-enc",
            "--reserve-vram",
            "3",
            "--disable-cuda-malloc",
            "--async-offload",
            "1",
        )
    )
    headless_server(work, config)


if __name__ == "__main__":
    run_image_workflow(
        MODEL,
        __doc__,
        image_node="4",
        prompt_node="6",
        prompt_key="prompt",
        prepare_adapter=prepare_server,
        copy_input=True,
        seed_nodes=("11",),
        seed_field="seed",
        save_node="13",
    )
