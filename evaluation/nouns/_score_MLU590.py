"""Extract Nouns evaluation features on MLU590."""

import sys

from evaluation.nouns._score import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    main(int(sys.argv[1]), "mlu:0", kid_device="cpu")
