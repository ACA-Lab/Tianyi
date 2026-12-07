"""Reconstruct a masked token span with T5 v1.1 XXL on MetaX C500."""

from tianyi.models.t5_denoising import main
from tianyi.models.t5_v11_xxl.infer import load

if __name__ == "__main__":
    main(load)
