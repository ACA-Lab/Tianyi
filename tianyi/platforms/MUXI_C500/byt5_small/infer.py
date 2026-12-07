"""Reconstruct a masked byte span with ByT5 Small on MetaX C500."""

from tianyi.models.byt5_small.infer import load
from tianyi.models.t5_denoising import main

if __name__ == "__main__":
    main(load, max_new_tokens=28)
