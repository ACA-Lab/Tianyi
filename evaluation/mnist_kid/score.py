import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .features import extract

SEED = 20261106


def kernel(x, y):
    return (x @ y.T / x.shape[1] + 1) ** 3


def off_diagonal_mean(matrix):
    n = len(matrix)
    return (matrix.sum() - np.trace(matrix)) / (n * (n - 1))


def mmd(gg, rr, gr):
    return float(off_diagonal_mean(gg) + off_diagonal_mean(rr) - 2 * gr.mean())


def score(generated, reference):
    generated = generated.astype(np.float64)
    reference = reference.astype(np.float64)
    gg = kernel(generated, generated)
    subsets, estimates = [], []
    for repeat in range(20):
        rng = np.random.default_rng(SEED + 1 + repeat)
        indices = np.sort(rng.choice(len(reference), size=1000, replace=False))
        subset = reference[indices]
        estimates.append(mmd(gg, kernel(subset, subset), kernel(generated, subset)))
        subsets.append(indices.tolist())

    fixed = reference[subsets[0]]
    rr, gr = kernel(fixed, fixed), kernel(generated, fixed)
    rng = np.random.default_rng(SEED + 2)
    bootstrap = []
    for _ in range(500):
        g = rng.integers(len(generated), size=len(generated))
        r = rng.integers(len(fixed), size=len(fixed))
        bootstrap.append(mmd(gg[np.ix_(g, g)], rr[np.ix_(r, r)], gr[np.ix_(g, r)]))
    return (
        {
            "kid_mean": float(np.mean(estimates)),
            "kid_sd": float(np.std(estimates, ddof=1)),
            "kid_min": min(estimates),
            "kid_max": max(estimates),
            "fixed_subset_bootstrap_95_percentile_interval": np.quantile(
                bootstrap, [0.025, 0.975]
            ).tolist(),
        },
        estimates,
        subsets,
        bootstrap,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Compute unbiased cubic MMD on 128-dimensional digit features."
    )
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--classifier", type=Path)
    parser.add_argument("--device", choices=("cuda", "npu"), default="cuda")
    args = parser.parse_args()
    if args.device == "npu":
        from tianyi.platforms.Ascend_910B.device import use_fp32

        if args.classifier is None:
            parser.error("Ascend scoring requires the A100 classifier")
        use_fp32()
    if args.count < 2:
        parser.error("Unbiased MMD needs at least two generated images")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    generated, reference, correct, model = extract(
        args.images, args.count, SEED, classifier=args.classifier, device=args.device
    )
    metrics, estimates, subsets, bootstrap = score(generated, reference)
    metrics.update(
        generated_count=len(generated),
        classifier_test_correct=correct,
        classifier_test_accuracy=correct / len(reference),
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.classifier is None:
        torch.save(
            {
                "state_dict": {
                    name: value.cpu() for name, value in model.state_dict().items()
                }
            },
            args.output_dir / "classifier.pt",
        )
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    np.savez_compressed(
        args.output_dir / "features.npz", generated=generated, reference=reference
    )
    (args.output_dir / "reference_subsets.json").write_text(json.dumps(subsets) + "\n")
    (args.output_dir / "kid_repeats.json").write_text(json.dumps(estimates) + "\n")
    (args.output_dir / "bootstrap.json").write_text(json.dumps(bootstrap) + "\n")


if __name__ == "__main__":
    main()
