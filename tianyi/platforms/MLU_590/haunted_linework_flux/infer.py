"""Generate an image with Haunted Linework FLUX on MLU590."""

from tianyi.platforms.MLU_590.flux_lora_rms_norm import load_with_cpu_rope, run

if __name__ == "__main__":
    run("haunted_linework_flux", __doc__, load_with_cpu_rope)
