"""Generate 128 × 128 pixel-art backgrounds with the published DDIM pipeline."""

from pathlib import Path

from diffusers import DDIMPipeline

from tianyi.models.unconditional_ddpm import run_cli


def main(*, device="cuda"):
    run_cli(
        Path(__file__).with_name("config.json"),
        device=device,
        pipeline_class=DDIMPipeline,
    )


if __name__ == "__main__":
    main()
