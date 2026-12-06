"""Run the NGA Inception feature extractor on MLU590."""

from evaluation.nga_artgan._score import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    main("mlu:0", "cpu")
