"""Edit an image with Krea 2 Turbo and depth control on MetaX C500."""

import os
from runpy import run_module

if __name__ == "__main__":
    # Run the upstream MMDiT blocks eagerly on MACA.
    os.environ["TORCHDYNAMO_DISABLE"] = "1"
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    run_module("tianyi.models.krea2_depth_controlnet.infer", run_name="__main__")
