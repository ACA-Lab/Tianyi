"""Animate a reference image with MAGREF Wan2.1 I2V Q6_K on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_to_video
from tianyi.models.magref_wan21_i2v_q6_k.infer import pack_reference
from tianyi.platforms.MLU_590.comfy_ltx import prepare_gguf_server

if __name__ == "__main__":
    run_image_to_video(
        Path(__file__).resolve().parents[3] / "models/magref_wan21_i2v_q6_k",
        __doc__,
        image_node="4",
        prompt_node="5",
        seed_nodes=("9",),
        seed_field="seed",
        save_node="16",
        prepare_image=pack_reference,
        prepare_adapter=prepare_gguf_server,
        server_module="tianyi.platforms.MLU_590.magref_wan21_i2v_q6_k.server",
    )
