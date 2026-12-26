"""Shared Clean-FID 0.1.35 scoring for the archived distribution tests."""

from pathlib import Path

import numpy as np
import torch

INCEPTION_SHA256 = "f58cb9b6ec323ed63459aa4fb441fe750cfe39fafad6da5cb504a16f19e958f4"


def prepare_inception():
    from cleanfid.downloads_helper import inception_url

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


def score_folders(
    generated, reference, *, batch_size, kid_seed, device="cpu", use_dataparallel=True
):
    from cleanfid import fid

    np.random.seed(kid_seed)
    kwargs = dict(
        fdir2=str(reference),
        mode="clean",
        device=torch.device(device),
        batch_size=batch_size,
        num_workers=0,
        use_dataparallel=use_dataparallel,
    )
    return float(fid.compute_fid(str(generated), **kwargs)), float(
        fid.compute_kid(str(generated), **kwargs)
    )


def kid_subset_scores(first, second, *, subset_size, num_subsets, seed):
    rng = np.random.RandomState(seed)
    dim = first.shape[1]
    scores = []
    for _ in range(num_subsets):
        x = first[rng.choice(len(first), subset_size, replace=False)]
        y = second[rng.choice(len(second), subset_size, replace=False)]
        within = (x @ x.T / dim + 1) ** 3 + (y @ y.T / dim + 1) ** 3
        cross = (x @ y.T / dim + 1) ** 3
        scores.append(
            (
                (within.sum() - np.trace(within)) / (subset_size - 1)
                - 2 * cross.sum() / subset_size
            )
            / subset_size
        )
    return np.asarray(scores, dtype=np.float64)
