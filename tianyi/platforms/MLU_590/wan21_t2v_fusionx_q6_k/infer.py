"""Generate a video with Wan2.1 T2V FusionX Q6_K on MLU590."""

from functools import partial
from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.models.ltxv_webp import encode_webp
from tianyi.platforms.MLU_590.wan_quantstack import prepare_server

if __name__ == "__main__":
    run_text_workflow(
        Path(__file__).resolve().parents[3] / "models/wan21_t2v_fusionx_q6_k",
        "5",
        __doc__,
        prepare_adapter=prepare_server,
        seed_nodes=("9",),
        seed_field="seed",
        save_node="11",
        encode=partial(encode_webp, fps=16),
        server_module="tianyi.platforms.MLU_590.wan_quantstack",
    )
