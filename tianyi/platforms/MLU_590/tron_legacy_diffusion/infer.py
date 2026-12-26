"""Run Tron Legacy Diffusion on MLU590."""

from tianyi.platforms.MLU_590.stable_diffusion import run_pretrained

if __name__ == "__main__":
    run_pretrained("tron_legacy_diffusion", __doc__)
