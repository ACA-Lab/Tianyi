"""Generate a Softpasty FLUX image on MLU590."""

from tianyi.platforms.MLU_590.flux_lora_rms_norm import run

if __name__ == "__main__":
    run("softpasty_flux_dev", __doc__)
