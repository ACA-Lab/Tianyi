"""Reconstruct masked spans with T5 v1.1 XL on MetaX C500."""

from tianyi.models.t5_denoising import main
from tianyi.models.t5_v11_xl.infer import load

if __name__ == "__main__":
    main(load, max_new_tokens=128)
