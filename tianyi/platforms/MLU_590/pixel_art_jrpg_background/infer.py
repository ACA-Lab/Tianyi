"""Generate pixel-art game backgrounds on MLU590."""

from tianyi.models.pixel_art_jrpg_background.infer import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    main(device="mlu:0")
