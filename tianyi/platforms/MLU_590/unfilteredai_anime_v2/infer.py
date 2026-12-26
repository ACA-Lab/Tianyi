"""Run UnfilteredAI Anime v2 on MLU590."""

from tianyi.platforms.MLU_590.stable_diffusion_xl import run_pretrained

if __name__ == "__main__":
    run_pretrained("unfilteredai_anime_v2", __doc__)
