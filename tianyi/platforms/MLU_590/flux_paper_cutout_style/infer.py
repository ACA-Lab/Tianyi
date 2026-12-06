"""Run FLUX Paper Cutout Style on MLU590."""

from tianyi.platforms.MLU_590.flux_lora import run_unfused

if __name__ == "__main__":
    run_unfused("flux_paper_cutout_style", __doc__)
