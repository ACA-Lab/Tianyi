"""Generate images with X-mix V2.0 on MetaX C500."""

from pathlib import Path

from tianyi.models.stable_diffusion import load_sd15_single_file
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    config = Path(__file__).resolve().parents[3] / "models/x_mix_v2/config.json"
    run_cli(load_sd15_single_file, config, __doc__)
