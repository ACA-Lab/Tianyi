"""Run Openjourney v4 on MLU590."""

from tianyi.platforms.MLU_590.stable_diffusion import run_pretrained

if __name__ == "__main__":
    run_pretrained("openjourney_v4", __doc__, upcast_vae=True)
