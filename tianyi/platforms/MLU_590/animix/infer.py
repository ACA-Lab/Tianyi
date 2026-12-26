"""Generate images with the AniMix checkpoint on MLU590."""

import torch_mlu  # noqa: F401

from tianyi.models.animix.infer import main

if __name__ == "__main__":
    main(device="mlu:0")
