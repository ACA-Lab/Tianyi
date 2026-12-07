"""Run pixelSplat's RealEstate10K test steps on MLU590."""

import sys

from tianyi.models.pixelsplat.infer import SOURCE
from tianyi.platforms.MLU_590.mvsplat.runner import test

if __name__ == "__main__":
    test(sys.argv[1:], SOURCE, matmul_tf32=False)
