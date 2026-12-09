"""Generate synthetic T1-weighted brain MRI volumes with NV-Generate-MR-Brain on MLU590."""

import torch
import torch_mlu  # noqa: F401

from tianyi.models.nv_generate_mr_brain.infer import AUTOENCODER, DENOISER
from tianyi.models.nv_generate_volume import main

if __name__ == "__main__":
    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True
    main(__doc__, "mr-brain", DENOISER, AUTOENCODER)
