"""Generate an SDXL product portrait from the EcomID reference photo."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.models.ecomid_sdxl.infer import prepare_assets
from tianyi.platforms.MLU_590.comfy_ltx import headless_server


def prepare(work, config):
    prepare_assets(work, config)
    headless_server(work, config)


if __name__ == "__main__":
    run_text_workflow(
        Path(__file__).resolve().parents[3] / "models/ecomid_sdxl",
        "5",
        __doc__,
        prepare_adapter=prepare,
        seed_nodes=("12",),
        seed_field="seed",
        save_node="14",
        output_prefix="image",
        server_module=f"{__package__}.server",
    )
