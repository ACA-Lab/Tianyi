"""Reconstruct an object mesh with TripoSR on MLU590."""

from tianyi.models.triposr.infer import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    main(device="mlu:0")
