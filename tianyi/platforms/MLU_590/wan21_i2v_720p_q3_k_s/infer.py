"""Animate a reference with Wan2.1 I2V 720p Q3_K_S on MLU590."""

from functools import partial
from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.models.ltxv_webp import encode_webp
from tianyi.platforms.MLU_590.comfy_ltx import prepare_gguf_server


def prepare_server(work, config):
    config["server_args"].append("--highvram")
    prepare_gguf_server(work, config)


if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_image_workflow(
        models / "wan21_i2v_720p_q3_k_s",
        __doc__,
        image_node="4",
        prompt_node="5",
        seed_nodes=("9",),
        seed_field="seed",
        save_node="11",
        prepare_adapter=prepare_server,
        encode=partial(encode_webp, fps=16),
        server_module="tianyi.platforms.MLU_590.wan21_i2v_720p_q3_k_s.server",
    )
