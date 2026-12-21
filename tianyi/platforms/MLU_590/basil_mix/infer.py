"""Generate Basil Mix images on MLU590."""

import torch_mlu  # noqa: F401

from tianyi.models.basil_mix.infer import main

if __name__ == "__main__":
    main(device="mlu:0")
