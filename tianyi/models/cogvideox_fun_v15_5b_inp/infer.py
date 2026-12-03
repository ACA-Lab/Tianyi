"""Generate a text-conditioned video with CogVideoX-Fun V1.5 5B InP."""

from pathlib import Path

from tianyi.models.cogvideox_fun_inpaint import generate

if __name__ == "__main__":
    generate(Path(__file__).with_name("config.json"), image_conditioned=False)
