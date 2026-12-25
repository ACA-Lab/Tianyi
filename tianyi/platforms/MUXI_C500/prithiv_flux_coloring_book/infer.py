"""Generate an image with the FLUX Coloring Book LoRA."""

from pathlib import Path
from unittest.mock import patch

from diffusers.models.transformers import transformer_flux

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MUXI_C500.flux_lora_offload import load_pipeline
from tianyi.platforms.MUXI_C500.shuttle_3_diffusion.infer import joint_attention

if __name__ == "__main__":
    with patch.object(transformer_flux, "dispatch_attention_fn", joint_attention):
        run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
