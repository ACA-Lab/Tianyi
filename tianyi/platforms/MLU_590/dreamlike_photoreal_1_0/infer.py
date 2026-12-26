"""Generate images with Dreamlike Photoreal 1.0 on MLU590."""

from tianyi.platforms.MLU_590.sd15_diffusers import run

if __name__ == "__main__":
    run("dreamlike_photoreal_1_0", __doc__, generator_device="mlu:0")
