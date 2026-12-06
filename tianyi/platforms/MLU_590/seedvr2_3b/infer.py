"""Restore a low-resolution image with SeedVR2 3B on MLU590."""

import torch_mlu  # noqa: F401

from tianyi.models.seedvr2_3b.infer import load_model, main, upscale  # noqa: F401

if __name__ == "__main__":
    main()
