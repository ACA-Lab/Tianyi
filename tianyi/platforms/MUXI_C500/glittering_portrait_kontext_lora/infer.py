"""Edit photos with the Glittering Portrait Kontext LoRA on MetaX C500."""

from pathlib import Path
from unittest.mock import patch

from diffusers.pipelines.flux import pipeline_flux_kontext

from tianyi.models.image_to_image import run_cli
from tianyi.models.kontext_dev.model import edit, load_pipeline
from tianyi.platforms.MUXI_C500.openfree_flux_pepe.infer import initial_noise

CONFIG = (
    Path(__file__).resolve().parents[3]
    / "models/glittering_portrait_kontext_lora/config.json"
)

if __name__ == "__main__":
    with patch.object(pipeline_flux_kontext, "randn_tensor", initial_noise):
        run_cli(load_pipeline, edit, CONFIG, __doc__)
