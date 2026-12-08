"""Upscale video with the LTX-2.3 pixel spatial adapter on MLU590."""

from tianyi.models.ltx23_pixel_upscaler.infer import main
from tianyi.platforms.MLU_590.ltx_restoration import prepare_server

if __name__ == "__main__":
    main(prepare_server)
