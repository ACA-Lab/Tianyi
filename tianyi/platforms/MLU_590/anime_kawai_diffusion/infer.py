"""Run Anime Kawai Diffusion on MLU590."""

from tianyi.platforms.MLU_590.stable_diffusion import run_pretrained

if __name__ == "__main__":
    run_pretrained("anime_kawai_diffusion", __doc__, upcast_vae=True)
