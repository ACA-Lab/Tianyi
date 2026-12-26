"""Edit RGB images with FLUX.1 Kontext Dev on MLU590."""

from pathlib import Path

from diffusers.models.transformers import transformer_flux

from tianyi.models.flux1_kontext_dev.infer import edit
from tianyi.models.image_to_image import run_cli
from tianyi.models.kontext_dev.model import load_base
from tianyi.platforms.MLU_590.flux_rope import rotary_tables
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = Path(__file__).resolve().parents[3] / "models/flux1_kontext_dev/config.json"


def load_pipeline(config):
    set_precision()
    transformer_flux.get_1d_rotary_pos_embed = rotary_tables
    pipe = load_base()
    pipe.enable_model_cpu_offload(device="mlu:0")
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, edit, CONFIG, __doc__)
