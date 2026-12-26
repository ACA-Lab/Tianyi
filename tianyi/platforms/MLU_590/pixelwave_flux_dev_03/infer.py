"""Generate images with PixelWave FLUX.1-dev 03 on MLU590."""

from pathlib import Path

from tianyi.models.comfy_video import run_text_workflow
from tianyi.platforms.MLU_590.comfy_ltx import headless_server

MODEL = Path(__file__).resolve().parents[3] / "models/pixelwave_flux_dev_03"


if __name__ == "__main__":
    run_text_workflow(
        MODEL,
        "4",
        __doc__,
        prepare_adapter=headless_server,
        seed_nodes=("9",),
        seed_field="seed",
        save_node="11",
        output_prefix="image",
    )
