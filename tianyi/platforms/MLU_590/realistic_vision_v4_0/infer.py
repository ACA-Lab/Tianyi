"""Run Realistic Vision V4.0 on MLU590."""

from tianyi.platforms.MLU_590.stable_diffusion import run_pretrained

if __name__ == "__main__":
    run_pretrained("realistic_vision_v4_0", __doc__, upcast_vae=True)
