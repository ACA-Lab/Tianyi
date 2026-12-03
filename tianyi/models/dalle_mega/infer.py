"""Generate images with the DALL-E Mega Flax checkpoint."""

from pathlib import Path

from tianyi.models.dalle_jax import run_cli

if __name__ == "__main__":
    run_cli(
        Path(__file__).with_name("config.json"), __doc__, use_checkpoint_defaults=True
    )
