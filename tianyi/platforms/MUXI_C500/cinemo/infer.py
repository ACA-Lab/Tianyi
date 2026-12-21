"""Animate a reference image with Cinemo on MetaX C500."""

import sys

if __name__ == "__main__":
    # Use PyTorch attention without importing MACA's optional FlashAttention extension.
    sys.modules["flash_attn"] = None
    from tianyi.models.cinemo.infer import main

    main()
