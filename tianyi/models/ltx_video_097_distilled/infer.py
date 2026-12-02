"""Generate video with LTX-Video 0.9.7 Distilled and the spatial latent upscaler."""

from pathlib import Path

from tianyi.models.ltx_spatial_upsample import run_cli

if __name__ == "__main__":
    run_cli(Path(__file__).with_name("config.json"), __doc__)
