"""Animate a reference image with Remade Matrix Shot on MLU590."""

from tianyi.platforms.MLU_590.comfy_wan_camera import run_frame_export

if __name__ == "__main__":
    run_frame_export("remade_matrix_shot", __doc__)
