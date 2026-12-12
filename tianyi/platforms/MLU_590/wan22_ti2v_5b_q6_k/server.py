"""Use the Wan2.2 TI2V convolution precision on MLU590."""

from tianyi.platforms.MLU_590.comfy_z_image_server import run
from tianyi.platforms.MLU_590.wan_quantstack import prepare

if __name__ == "__main__":
    run(prepare, convolution_tf32=True)
