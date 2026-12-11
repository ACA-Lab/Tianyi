"""Generate images with Illustration Diffusion on MLU590."""

from tianyi.platforms.MLU_590.stable_diffusion_single_file import run

if __name__ == "__main__":
    run("illustration_diffusion", __doc__, scheduler="PNDMScheduler")
