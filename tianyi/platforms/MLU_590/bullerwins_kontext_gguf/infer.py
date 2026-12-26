"""Edit an image with Bullerwins FLUX.1 Kontext Q4_K_M on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_image_workflow
from tianyi.platforms.MLU_590.comfy_ltx import prepare_gguf_server

MODEL = Path(__file__).resolve().parents[3] / "models/bullerwins_kontext_gguf"


def prepare_server(work, config):
    prepare_gguf_server(work, config)
    config["server_args"].extend(
        ("--reserve-vram", "4", "--use-pytorch-cross-attention")
    )


if __name__ == "__main__":
    run_image_workflow(
        MODEL,
        __doc__,
        image_node="4",
        prompt_node="7",
        seed_nodes=("13",),
        seed_field="seed",
        save_node="15",
        prepare_adapter=prepare_server,
        server_module="tianyi.platforms.MLU_590.bullerwins_kontext_gguf.server",
        copy_input=True,
    )
