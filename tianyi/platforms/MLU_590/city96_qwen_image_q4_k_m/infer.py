"""Generate images with city96 Qwen-Image Q4_K_M on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.platforms.MLU_590.comfy_ltx import prepare_gguf_server


def prepare_server(work, config):
    config["server_args"].append("--use-pytorch-cross-attention")
    prepare_gguf_server(work, config)


if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_text_workflow(
        models / "city96_qwen_image_q4_k_m",
        "100",
        __doc__,
        prepare_adapter=prepare_server,
        seed_nodes=("95",),
        seed_field="seed",
        save_node="102",
        output_prefix="image",
        server_module="tianyi.platforms.MLU_590.comfy_z_image_server",
    )
