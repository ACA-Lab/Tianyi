import os
import sys
from pathlib import Path

if __name__ == "__main__":
    # NumPy 1.26 without AVX-512 reproduces the rounded pixels in the 50 reference views.
    os.environ["NPY_DISABLE_CPU_FEATURES"] = "AVX512F"
    sys.path.insert(0, "/opt/sd15")

    from evaluation.polyhaven_sun._benchmark import prepare

    prepare(int(sys.argv[1]), Path("/outputs"))
