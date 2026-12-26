"""Run Pi3 scene reconstruction on MLU590."""

from tianyi.models.pi3.infer import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    main(device="mlu:0")
