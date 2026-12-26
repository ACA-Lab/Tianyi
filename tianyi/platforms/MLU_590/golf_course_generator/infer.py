"""Generate images with Golf Course Generator on MLU590."""

from tianyi.platforms.MLU_590.sd15_diffusers import run

if __name__ == "__main__":
    run("golf_course_generator", __doc__, generator_device="mlu:0")
