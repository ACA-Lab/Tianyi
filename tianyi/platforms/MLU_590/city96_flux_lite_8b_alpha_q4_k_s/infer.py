"""Generate images with FLUX.1 Lite 8B Alpha Q4_K_S on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.platforms.MLU_590.comfy_ltx import prepare_gguf_server


def prepare_server(work, config):
    config["server_args"].append("--highvram")
    prepare_gguf_server(work, config)


if __name__ == "__main__":
    model = (
        Path(__file__).resolve().parents[3] / "models/city96_flux_lite_8b_alpha_q4_k_s"
    )
    run_text_workflow(
        model,
        "4",
        __doc__,
        prepare_adapter=prepare_server,
        seed_nodes=("9",),
        seed_field="seed",
        save_node="11",
        output_prefix="image",
        server_module="tianyi.platforms.MLU_590.comfy_z_image_server",
    )
