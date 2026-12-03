"""Generate video with Wan2.2-Fun A14B InP with HPS2.1 Reward LoRAs."""

from pathlib import Path

from tianyi.models.wan22_fun import generate

if __name__ == "__main__":
    generate(Path(__file__).with_name("config.json"))
