"""Predict scene geometry and camera poses with Pi3X in RGB-only mode."""

from functools import partial

import torch
from pi3.models.pi3x import Pi3X

from tianyi.models.pi3.infer import load_model, read_requests, run_requests


def main(device="cuda:0"):
    requests = read_requests(__doc__)
    torch.manual_seed(42)
    model = load_model(
        Pi3X(), "yyfz233/Pi3X", "bb1deea4d7423de5b30691739cb451a3f57dc1d5", device
    )
    run_requests(partial(model, with_prior=False), requests, device)


if __name__ == "__main__":
    main()
