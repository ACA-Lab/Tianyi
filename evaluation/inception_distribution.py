"""Pool features and low-rank FID/KID for small image collections."""

import numpy as np
import torch


@torch.inference_mode()
def features(images, model, transform, *, device="cuda"):
    vectors = []
    for start in range(0, len(images), 16):
        batch = torch.stack([transform(image) for image in images[start : start + 16]])
        vectors.append(model(batch.to(device)).float().cpu().numpy())
    return np.concatenate(vectors)


def distribution_scores(real, fake):
    real_mean, fake_mean = real.mean(axis=0), fake.mean(axis=0)
    centered_real = (real - real_mean) / np.sqrt(len(real) - 1)
    centered_fake = (fake - fake_mean) / np.sqrt(len(fake) - 1)
    # At this sample count, the low-rank factors avoid a 2048-square matrix square root.
    singular_values = np.linalg.svd(centered_real @ centered_fake.T, compute_uv=False)
    fid = (
        np.square(real_mean - fake_mean).sum()
        + np.square(centered_real).sum()
        + np.square(centered_fake).sum()
        - 2 * singular_values.sum()
    )
    rng = np.random.default_rng(42)
    dimension = real.shape[1]
    kids = []
    for _ in range(100):
        r = real[rng.choice(len(real), size=50, replace=False)]
        f = fake[rng.choice(len(fake), size=50, replace=False)]
        rr = (r @ r.T / dimension + 1) ** 3
        ff = (f @ f.T / dimension + 1) ** 3
        rf = (r @ f.T / dimension + 1) ** 3
        kids.append(
            float(
                (rr.sum() - np.trace(rr)) / (50 * 49)
                + (ff.sum() - np.trace(ff)) / (50 * 49)
                - 2 * rf.mean()
            )
        )
    return {
        "fid": max(float(fid), 0.0),
        "kid": float(np.mean(kids)),
        "kid_std": float(np.std(kids, ddof=1)),
    }
