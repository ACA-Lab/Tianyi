"""Generate images with Unsloth Qwen-Image-2512 Q4_K_M on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

MODEL = Path(__file__).resolve().parents[3] / "models/unsloth_qwen_image_2512_q4_k_m"
GGUF_NODE = Path("/opt/tianyi/ltx-distilled-gguf/custom_nodes/GGUF")


def prepare_server(work, config):
    nodes = work / "custom_nodes"
    nodes.mkdir()
    (nodes / "ComfyUI-GGUF").symlink_to(GGUF_NODE, target_is_directory=True)
    config["server_args"].extend(
        ("--base-directory", work, "--bf16-vae", "--fp16-text-enc")
    )
    headless_server(work, config)


if __name__ == "__main__":
    run_text_workflow(
        MODEL,
        "4",
        __doc__,
        prepare_adapter=prepare_server,
        seed_nodes=("8",),
        seed_field="seed",
        save_node="10",
        output_prefix="image",
    )
