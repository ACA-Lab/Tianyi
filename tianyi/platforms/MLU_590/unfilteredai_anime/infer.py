"""Run UnfilteredAI Anime on MLU590."""

from tianyi.platforms.MLU_590.stable_diffusion_xl import run_pretrained

if __name__ == "__main__":
    run_pretrained("unfilteredai_anime", __doc__, upcast_vae=True)
