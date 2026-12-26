"""Generate images with FLUX.2-dev IQ4_NL on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.platforms.MLU_590.comfy_ltx import prepare_gguf_server


def prepare(work, config):
    prepare_gguf_server(work, config)
    config["server_args"].extend(
        ("--disable-dynamic-vram", "--use-pytorch-cross-attention")
    )


if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_text_workflow(
        models / "gguf_org_flux2_dev_iq4_nl",
        "6",
        __doc__,
        prepare_adapter=prepare,
        seed_nodes=("25",),
        seed_field="noise_seed",
        save_node="9",
        output_prefix="image",
        server_module="tianyi.platforms.MLU_590.gguf_org_flux2_dev_iq4_nl.server",
    )
