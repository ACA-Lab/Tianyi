"""Generate a portrait with SDXL EcomID on MetaX C500."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.models.ecomid_sdxl.infer import prepare_assets

MODEL_DIR = Path(__file__).resolve().parents[3] / "models/ecomid_sdxl"

if __name__ == "__main__":
    run_text_workflow(
        MODEL_DIR,
        "5",
        __doc__,
        prepare_adapter=prepare_assets,
        seed_nodes=("12",),
        seed_field="seed",
        save_node="14",
        output_prefix="image",
        server_args=(
            "--fp16-unet",
            "--fp16-text-enc",
            "--fp32-vae",
            "--disable-all-custom-nodes",
            "--whitelist-custom-nodes",
            "EcomID",
            "table_euler",
        ),
    )
