"""Run the MagicTime RcnzCartoon preset on MLU590."""

from tianyi.models.magictime.infer import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    main("mlu:0")
