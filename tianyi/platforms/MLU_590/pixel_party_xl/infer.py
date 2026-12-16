"""Generate images with the Pixel Party XL UNet on MLU590."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime

CONFIG = Path(__file__).resolve().parents[3] / "models/pixel_party_xl/config.json"


def load_pipeline(config):
    prepare_runtime()
    from tianyi.models.pixel_party_xl.infer import load_pipeline as load_pixel_party
    from tianyi.platforms.MLU_590.group_norm import use_centered_group_norm

    pipe = load_pixel_party(config, device="mlu:0")
    use_centered_group_norm(pipe.unet)
    use_centered_group_norm(pipe.vae)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
