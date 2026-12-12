"""Prepare the VACE clips and compare RAFT motion fields on MLU590."""

from tianyi.platforms.MLU_590.precision import set_precision

from .protocol import main

if __name__ == "__main__":
    set_precision()
    main(device="mlu")
