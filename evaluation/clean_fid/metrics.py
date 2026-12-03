"""Shared Clean-FID 0.1.35 scoring for the archived distribution tests."""

from pathlib import Path

import numpy as np
import torch
from cleanfid import fid
from cleanfid.downloads_helper import inception_url

INCEPTION_SHA256 = "f58cb9b6ec323ed63459aa4fb441fe750cfe39fafad6da5cb504a16f19e958f4"


def prepare_inception():
    name = Path(inception_url).name
    cache = Path(torch.hub.get_dir()) / "checkpoints" / name
    if not cache.is_file():
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(
            inception_url, str(cache), hash_prefix=INCEPTION_SHA256
        )
    # Clean-FID 0.1.35 expects the TorchScript weights at this path on Linux.
    path = Path("/tmp") / name
    if not path.exists():
        path.symlink_to(cache)


def score_folders(generated, reference, *, batch_size, kid_seed, device="cpu"):
    np.random.seed(kid_seed)
    kwargs = dict(
        fdir2=str(reference),
        mode="clean",
        device=torch.device(device),
        batch_size=batch_size,
        num_workers=0,
    )
    return float(fid.compute_fid(str(generated), **kwargs)), float(
        fid.compute_kid(str(generated), **kwargs)
    )
