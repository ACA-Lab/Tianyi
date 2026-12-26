"""Recover camera poses from multiple images on MLU590."""

from tianyi.models.fast3r.infer import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    main(device="mlu:0")
