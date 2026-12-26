"""Refine an RGBA view and its coarse mesh on MLU590."""

from tianyi.models.ultrashape.infer import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    main()
