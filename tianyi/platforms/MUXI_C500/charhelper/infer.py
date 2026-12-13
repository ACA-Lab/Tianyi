"""Generate images with CharHelper on MetaX C500."""

from pathlib import Path

from tianyi.models.charhelper import infer
from tianyi.models.text_to_image import generate_image, run_cli
from tianyi.platforms.MUXI_C500.charhelper.clip_sdpa import use_causal_sdpa


def load_pipeline(config):
    pipe = infer.load_pipeline(config)
    use_causal_sdpa(pipe.text_encoder)
    return pipe


def generate(pipe, prompt, **sampling):
    # The released SD 2.1 UNet uses a 96 × 96 latent grid.
    size = pipe.unet.config.sample_size * pipe.vae_scale_factor
    sampling.update(width=size, height=size)
    return generate_image(pipe, prompt, **sampling)


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
        generate=generate,
    )
