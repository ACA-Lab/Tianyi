"""Generate a video with CogVideoX-Fun 2B InP."""

from pathlib import Path

from tianyi.models.cogvideox_fun_inpaint import generate

if __name__ == "__main__":
    generate(Path(__file__).with_name("config.json"))
