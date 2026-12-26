"""Generate images with FLUX Midjourney Mix2 on MLU590."""

from tianyi.platforms.MLU_590.flux_lora_philox import run

if __name__ == "__main__":
    run("strangerzone_flux_midjourney_mix2", __doc__)
