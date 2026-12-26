"""Animate a starting frame with Wan2.1 FLF2V Q3_K_S on MLU590."""

from functools import partial
from pathlib import Path

from tianyi.models.comfy_video import run_image_to_video
from tianyi.models.ltxv_webp import encode_webp
from tianyi.platforms.MLU_590.wan21_i2v_fusionx_q6_k.infer import prepare

if __name__ == "__main__":
    run_image_to_video(
        Path(__file__).resolve().parents[3] / "models/wan21_flf2v_q3_k_s",
        __doc__,
        image_node="4",
        prompt_node="5",
        seed_nodes=("9",),
        seed_field="seed",
        save_node="11",
        encode=partial(encode_webp, fps=16),
        prepare_adapter=prepare,
        server_module="tianyi.platforms.MLU_590.wan21_flf2v_q3_k_s.server",
    )
