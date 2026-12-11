"""Generate images with Chilled Remix v2 on MLU590."""

from tianyi.platforms.MLU_590.stable_diffusion_single_file import run

if __name__ == "__main__":
    run("chilled_remix", __doc__, scheduler="KDPM2AncestralDiscreteScheduler")
