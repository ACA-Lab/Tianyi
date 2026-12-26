"""Generate a video from an image and prompt with TurboWan 2.2 on MLU590."""

from pathlib import Path

from tianyi.models.turbowan import run_cli

if __name__ == "__main__":
    model = Path(__file__).resolve().parents[3] / "models/turbowan22_a14b_i2v"
    source = Path("/opt/tianyi/turbodiffusion/wan22/turbodiffusion/inference")
    run_cli(model / "config.json", __doc__, image_conditioned=True, source=source)
