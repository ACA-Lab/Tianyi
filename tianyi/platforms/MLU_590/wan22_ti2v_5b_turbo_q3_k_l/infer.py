"""Animate a reference with Wan2.2 TI2V 5B Turbo Q3_K_L on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.platforms.MLU_590.comfy_ltx import prepare_gguf_server


def prepare_server(work, config):
    config["server_args"].append("--use-pytorch-cross-attention")
    prepare_gguf_server(work, config)


if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_image_workflow(
        models / "wan22_ti2v_5b_turbo_q3_k_l",
        __doc__,
        image_node="7",
        prompt_node="5",
        seed_nodes=("9",),
        seed_field="seed",
        save_node="12",
        prepare_adapter=prepare_server,
        server_module="tianyi.platforms.MLU_590.wan22_ti2v_5b_turbo_q3_k_l.server",
    )
