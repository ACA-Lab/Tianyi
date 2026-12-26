"""Generate images with HRRZG Style on MLU590."""

from tianyi.platforms.MLU_590.sd15_diffusers import run

if __name__ == "__main__":
    run("hrrzg_style", __doc__, generator_device="cpu")
