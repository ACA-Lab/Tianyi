"""Score the Vista4D clips on MLU590."""

from evaluation.vista4d_camera.score import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    main("mlu:0")
