"""Recreate the frozen MNIST feature classifier used by the A100 evaluation."""

import argparse
from pathlib import Path

import torch
from torchvision.datasets import MNIST

from .features import check_classifier, fit_classifier
from .score import SEED


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    train = MNIST(Path(torch.hub.get_dir()) / "mnist", train=True, download=True)
    state = fit_classifier(train, SEED).cpu().state_dict()
    check_classifier(state)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, args.output)


if __name__ == "__main__":
    main()
