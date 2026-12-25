"""Generate images with KREA's aesthetic ControlNet on MLU590."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.group_norm import use_centered_group_norm
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime
from tianyi.platforms.MLU_590.sdxl_philox import generate as generate_euler


def load_pipeline(config):
    prepare_runtime()
    from tianyi.models.krea_aesthetic_controlnet.infer import load_pipeline as load_krea

    conditioned = load_krea(config, device="mlu:0")
    pipe = conditioned.func
    for model in (pipe.unet, pipe.controlnet, pipe.vae):
        use_centered_group_norm(model, compensate=True)
    return conditioned


def generate(conditioned, prompt, **sampling):
    return generate_euler(
        conditioned.func, prompt, positive_zero=True, **conditioned.keywords, **sampling
    )


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).resolve().parents[3]
        / "models/krea_aesthetic_controlnet/config.json",
        __doc__,
        generate=generate,
        sampling_overrides={"generator_device": "mlu:0"},
    )
