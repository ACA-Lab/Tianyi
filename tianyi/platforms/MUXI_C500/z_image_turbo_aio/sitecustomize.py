"""Keep ComfyUI on PyTorch kernels for the C500 FP8 checkpoint."""

import sys

sys.modules["triton"] = None
