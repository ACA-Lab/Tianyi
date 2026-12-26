"""Match the archived attention and convolution precision in the Comfy subprocess."""

import torch

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
