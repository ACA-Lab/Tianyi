"""Generate images with Unsloth Z-Image Q8_0 on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.platforms.MLU_590.comfy_ltx import prepare_gguf_server


def prepare_server(work, config):
    config["server_args"].extend(("--disable-cuda-malloc", "--async-offload", "2"))
    prepare_gguf_server(work, config)


if __name__ == "__main__":
    model = Path(__file__).resolve().parents[3] / "models/unsloth_z_image_q8"
    run_text_workflow(
        model,
        "4",
        __doc__,
        prepare_adapter=prepare_server,
        seed_nodes=("7",),
        seed_field="seed",
        save_node="9",
        output_prefix="image",
        server_module="tianyi.platforms.MLU_590.comfy_z_image_server",
    )
