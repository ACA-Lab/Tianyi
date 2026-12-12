"""Generate images with the Shakker FLUX Vector Journey LoRA."""

from pathlib import Path

from tianyi.models.text_to_image import generate_image, run_cli


def generate(pipe, prompt, **sampling):
    prompt = f"{prompt}, artistic style blends reality and illustration elements."
    return generate_image(pipe, prompt, **sampling)


def main():
    from tianyi.models.diffusion_lora import load_fused_flux_cuda

    run_cli(
        load_fused_flux_cuda,
        Path(__file__).with_name("config.json"),
        __doc__,
        generate=generate,
    )


if __name__ == "__main__":
    main()
