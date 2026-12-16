"""Generate illustrations with Ghibli Characters FLUX LoRA on MLU590."""

from tianyi.platforms.MLU_590.flux_lora_philox import run

if __name__ == "__main__":
    run("ghibli_characters_flux_lora", __doc__)
