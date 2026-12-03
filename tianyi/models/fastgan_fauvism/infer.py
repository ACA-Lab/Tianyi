"""Generate Fauvist still lifes with the HugGAN FastGAN checkpoint."""

from pathlib import Path

from tianyi.models.fastgan import run_cli

if __name__ == "__main__":
    run_cli(Path(__file__).with_name("config.json"))
