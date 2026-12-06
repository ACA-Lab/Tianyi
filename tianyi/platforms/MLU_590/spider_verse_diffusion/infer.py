"""Run Spider-Verse Diffusion on MLU590."""

from tianyi.platforms.MLU_590.stable_diffusion import run_pretrained

if __name__ == "__main__":
    run_pretrained("spider_verse_diffusion", __doc__)
