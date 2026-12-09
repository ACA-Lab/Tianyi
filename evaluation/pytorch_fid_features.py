"""Load the TensorFlow-compatible Inception weights used by PyTorch FID."""

from itertools import islice
from pathlib import Path

import numpy as np
import torch
from pytorch_fid.inception import FID_WEIGHTS_URL, InceptionV3
from scipy import linalg
from torchvision.transforms.functional import to_tensor

INCEPTION_SHA256 = "6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2"


def load_inception(device):
    checkpoint = (
        Path(torch.hub.get_dir()) / "checkpoints" / FID_WEIGHTS_URL.rsplit("/", 1)[-1]
    )
    if not checkpoint.exists():
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(
            FID_WEIGHTS_URL, str(checkpoint), hash_prefix=INCEPTION_SHA256
        )
    return (
        InceptionV3(
            [InceptionV3.BLOCK_INDEX_BY_DIM[2048]],
            resize_input=True,
            normalize_input=True,
            use_fid_inception=True,
        )
        .to(device)
        .eval()
    )


@torch.inference_mode()
def extract_features(model, patches, batch_size, *, device="cuda"):
    chunks = []
    tensors = map(to_tensor, patches)
    while batch := list(islice(tensors, batch_size)):
        chunks.append(model(torch.stack(batch).to(device))[0].flatten(1).cpu().numpy())
    return np.concatenate(chunks)


def frechet_distance(generated, reference):
    difference = generated.mean(0) - reference.mean(0)
    g_cov = np.cov(generated, rowvar=False)
    r_cov = np.cov(reference, rowvar=False)
    root, _ = linalg.sqrtm(g_cov.dot(r_cov), disp=False)
    if not np.isfinite(root).all():
        ridge = np.eye(2048) * 1e-6
        root = linalg.sqrtm((g_cov + ridge).dot(r_cov + ridge))
    return float(difference.dot(difference) + np.trace(g_cov + r_cov - 2 * root.real))


def kernel(x, y):
    return (x @ y.T / 2048.0 + 1.0) ** 3


def polynomial_kid(generated, reference, *, subset_size=1000, seed=42, device="cuda"):
    rng = np.random.RandomState(seed)
    generated = torch.from_numpy(generated).to(device, torch.float64)
    reference = torch.from_numpy(reference).to(device, torch.float64)
    denominator = subset_size * (subset_size - 1)
    values = []
    for _ in range(100):
        x = generated[rng.choice(len(generated), subset_size, replace=False)]
        y = reference[rng.choice(len(reference), subset_size, replace=False)]
        xx, yy, xy = kernel(x, x), kernel(y, y), kernel(x, y)
        value = (
            (xx.sum() - xx.diagonal().sum()) / denominator
            + (yy.sum() - yy.diagonal().sum()) / denominator
            - 2 * xy.mean()
        )
        values.append(value.item())
    return float(np.mean(values)), float(np.std(values, ddof=1))
