"""Generate Anything F222 Elysium images on MLU590."""

import torch_mlu  # noqa: F401

from tianyi.models.anything_f222_elysium.infer import main

if __name__ == "__main__":
    main(device="mlu:0")
