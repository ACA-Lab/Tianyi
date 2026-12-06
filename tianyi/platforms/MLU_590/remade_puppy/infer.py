"""Animate a reference image with Remade Puppy on MLU590."""

from tianyi.models.remade_puppy.infer import add_trigger
from tianyi.platforms.MLU_590.comfy_wan_camera import run

if __name__ == "__main__":
    run("remade_puppy", __doc__, format_prompt=add_trigger)
