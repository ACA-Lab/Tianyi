"""Animate a reference image with Remade Inflate on MLU590."""

from tianyi.platforms.MLU_590.comfy_wan_camera import run_frame_export

if __name__ == "__main__":
    run_frame_export("remade_inflate", __doc__, preset="medium")
