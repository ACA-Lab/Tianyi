"""Compute Fréchet distance and unbiased polynomial MMD from paired feature sets."""

import numpy as np


def frechet(generated, reference):
    x = generated.mean(0)
    y = reference.mean(0)
    a = (generated - x) / np.sqrt(len(generated) - 1)
    b = (reference - y) / np.sqrt(len(reference) - 1)
    # The nonzero singular values give the covariance square-root trace.
    cross = np.linalg.svd(a @ b.T, compute_uv=False).sum()
    return float(np.sum((x - y) ** 2) + np.sum(a * a) + np.sum(b * b) - 2 * cross)


def kid(generated, reference):
    dim = generated.shape[1]
    xx = (generated @ generated.T / dim + 1) ** 3
    yy = (reference @ reference.T / dim + 1) ** 3
    xy = (generated @ reference.T / dim + 1) ** 3
    n, m = len(generated), len(reference)
    return float(
        (xx.sum() - np.trace(xx)) / (n * (n - 1))
        + (yy.sum() - np.trace(yy)) / (m * (m - 1))
        - 2 * xy.mean()
    )
