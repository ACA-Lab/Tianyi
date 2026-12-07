"""Compute commaVQ next-frame token logits on MLU590."""

from tianyi.models.commavq_gpt2m.infer import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    main("mlu:0")
