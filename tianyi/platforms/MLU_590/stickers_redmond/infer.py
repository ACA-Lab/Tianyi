"""Generate a sticker with StickersRedmond on MLU590."""

from tianyi.platforms.MLU_590.sdxl_philox import generate_from_first_draw, run

if __name__ == "__main__":
    run("stickers_redmond", __doc__, generate_image_fn=generate_from_first_draw)
