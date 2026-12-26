"""Generate images with the Illustrious EyeSize slider on MLU590."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime

CONFIG = Path(__file__).resolve().parents[3] / "models/illustrious_eye_size/config.json"


def load_pipeline(config):
    prepare_runtime()
    import torch

    from tianyi.models.illustrious_eye_size.infer import load_components
    from tianyi.platforms.MLU_590.group_norm import use_centered_group_norm

    torch.set_num_threads(4)
    pipe = load_components(config).to(dtype=torch.float16)
    pipe.vae.float()
    pipe.vae.register_to_config(force_upcast=False)
    use_centered_group_norm(pipe.unet)
    return pipe.to("mlu:0")


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
