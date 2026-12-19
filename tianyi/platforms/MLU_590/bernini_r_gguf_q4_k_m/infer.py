"""Generate a Bernini-R video with the two Q4_K_M experts on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.platforms.MLU_590.comfy_ltx import prepare_native_server


def prepare_server(work, config):
    prepare_native_server(work, config)
    config["server_args"].extend(
        (
            "--fp16-unet",
            "--fp16-text-enc",
            "--bf16-vae",
            "--use-pytorch-cross-attention",
            "--async-offload",
            "2",
        )
    )


if __name__ == "__main__":
    run_text_workflow(
        Path(__file__).resolve().parents[3] / "models/bernini_r_gguf_q4_k_m",
        "5",
        __doc__,
        prepare_adapter=prepare_server,
        seed_nodes=("11",),
        save_node="16",
        output_key="berninir_video",
        server_module=f"{__package__}.server",
    )
