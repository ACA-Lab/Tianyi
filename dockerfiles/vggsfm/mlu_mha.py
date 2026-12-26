"""Select PyTorch's general MHA path; all projections/attention stay on MLU."""

import torch


def configure():
    # Native MLU fused bias/rescale-QKV Triton compilation fails for real tracker.
    # CUDA autocast already rejects this fastpath in original PyTorch MHA.
    torch.backends.mha.set_fastpath_enabled(False)
