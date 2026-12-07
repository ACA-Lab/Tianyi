"""Reconstruct a masked token span with UMT5 XXL on MetaX C500."""

from tianyi.models.t5_denoising import main
from tianyi.models.umt5_xxl.infer import load

if __name__ == "__main__":
    main(load)
