"""Generate a video with Wan2.2 T2V A14B Q4_K_M on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.platforms.MLU_590.wan_quantstack import prepare_server


def prepare(work, config):
    prepare_server(work, config)
    config["server_args"].extend(("--async-offload", "2"))


if __name__ == "__main__":
    run_text_workflow(
        Path(__file__).resolve().parents[3] / "models/wan22_t2v_a14b_q4_k_m",
        "5",
        __doc__,
        prepare_adapter=prepare,
        seed_nodes=("10",),
        seed_field="noise_seed",
        save_node="14",
        server_module="tianyi.platforms.MLU_590.wan_quantstack",
    )
