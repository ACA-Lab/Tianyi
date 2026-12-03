"""Clean-FID Inception features and cubic KID for paired reference and generated images."""

import numpy as np
import torch
from cleanfid.fid import get_files_features
from cleanfid.inception_torchscript import InceptionV3W

from evaluation.clean_fid.metrics import prepare_inception


def paired_kid(reference, reconstructed):
    def off_diagonal(x, y):
        kernel = (x @ y.T / x.shape[1] + 1) ** 3
        return float(kernel.sum() - np.trace(kernel))

    n = len(reference)
    pairs = n * (n - 1)
    return (
        off_diagonal(reference, reference) / pairs
        + off_diagonal(reconstructed, reconstructed) / pairs
        - 2 * off_diagonal(reference, reconstructed) / pairs
    )


def score_paired_files(paths, features_path):
    prepare_inception()
    torch.set_num_threads(4)
    extractor = InceptionV3W("/tmp", download=False, resize_inside=False).cpu().eval()
    ref, gen = (
        get_files_features(
            files,
            model=extractor,
            num_workers=0,
            batch_size=8,
            device=torch.device("cpu"),
            mode="clean",
        ).astype(np.float64)
        for files in paths
    )
    np.savez_compressed(
        features_path,
        reference_features=ref,
        reconstruction_features=gen,
    )
    return paired_kid(ref, gen)
