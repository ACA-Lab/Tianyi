"""Generate a text-conditioned video with Wan2.2 TI2V 5B Q6_K on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.platforms.MLU_590.wan22_t2v_a14b_q4_k_m.infer import prepare

if __name__ == "__main__":
    run_text_workflow(
        Path(__file__).resolve().parents[3] / "models/wan22_ti2v_5b_q6_k",
        "5",
        __doc__,
        prepare_adapter=prepare,
        seed_nodes=("9",),
        seed_field="seed",
        save_node="12",
        server_module="tianyi.platforms.MLU_590.wan22_ti2v_5b_q6_k.server",
    )
