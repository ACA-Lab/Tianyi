"""Generate a silent HuMo clip from a photo and a caption on MLU590."""

from pathlib import Path

from tianyi.platforms.MLU_590.comfy_ltx import prepare_native_server
from tianyi.platforms.MLU_590.wan_gguf import run_i2v

MODEL = "wan21_humo_17b_q4_k_s"


def prepare(work, config):
    prepare_native_server(work, config)
    nodes = Path(__file__).resolve().parents[3] / "models" / MODEL / "custom_nodes"
    (work / "custom_nodes/humo").symlink_to(nodes, target_is_directory=True)
    config["server_args"].extend(
        (
            "--disable-dynamic-vram",
            "--fp16-unet",
            "--fp16-text-enc",
            "--bf16-vae",
            "--use-pytorch-cross-attention",
        )
    )


if __name__ == "__main__":
    run_i2v(
        MODEL,
        __doc__,
        image_node="4",
        prompt_node="5",
        seed_nodes=("11",),
        save_node="14",
        copy_input=True,
        prepare_adapter=prepare,
        server_module="tianyi.platforms.MLU_590.wan21_humo_17b_q4_k_s.server",
    )
