"""Generate an image from a reference and a prompt with XLabs IP-Adapter v2."""

from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime
from tianyi.platforms.MLU_590.xlabs_ip_adapter import load_pipeline

if __name__ == "__main__":
    prepare_runtime()
    from tianyi.models.xlabs_ip_adapter import generate

    models = Path(__file__).resolve().parents[3] / "models"
    run_cli(
        load_pipeline,
        generate,
        models / "xlabs_flux_ip_adapter_v2/config.json",
        __doc__,
    )
