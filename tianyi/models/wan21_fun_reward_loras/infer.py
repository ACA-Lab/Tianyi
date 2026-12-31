"""Generate a video from text with Wan2.1-Fun-Reward-LoRAs."""

from pathlib import Path

from tianyi.models.wan21_fun import generate

if __name__ == "__main__":
    # The A100 evaluation rounded RGB values before encoding with libx264.
    generate(Path(__file__).with_name("config.json"), writer="rounded")
