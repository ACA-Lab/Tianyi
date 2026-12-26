"""Animate a human portrait with LivePortrait on MLU590."""

import torch_mlu  # noqa: F401

from tianyi.models.liveportrait.infer import main

if __name__ == "__main__":
    main(__doc__)
