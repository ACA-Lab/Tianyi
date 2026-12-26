"""Animate a reference image with Wan2.1 I2V 480P Q4_K_M on MLU590."""

from PIL import Image, ImageSequence

from tianyi.models.video_diffusion import write_video
from tianyi.platforms.MLU_590.wan_gguf import run_i2v


def encode(files, output):
    with Image.open(files[0]) as animation:
        frames = ImageSequence.Iterator(animation)
        write_video(frames, output, fps=16, format="FFMPEG")


if __name__ == "__main__":
    run_i2v(
        "wan21_i2v_480p_q4_k_m",
        __doc__,
        server_args=("--reserve-vram", "6", "--highvram"),
        image_node="4",
        prompt_node="5",
        seed_nodes=("9",),
        seed_field="seed",
        save_node="11",
        encode=encode,
    )
