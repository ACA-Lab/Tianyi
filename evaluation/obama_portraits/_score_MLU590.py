"""Extract the portrait features on MLU590 and run the shared KID scorer."""

from evaluation.obama_portraits._score import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    main("mlu:0")
