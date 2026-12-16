"""Sample unconditional DeepMind Lab clips with MiniSora on MLU590."""

import torch_mlu  # noqa: F401

from tianyi.models.minisora_dmlab.infer import main

if __name__ == "__main__":
    main(device="mlu:0")
